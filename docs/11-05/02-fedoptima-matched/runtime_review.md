# Independent runtime review — initial prelaunch implementation

Reviewed 2026-11-05 00:24 KST. This report records the read-time implementation, before the primary agent's concurrent fixes. It is not an approval of a subsequently modified tree.

Scope: `hsfl/{runtime,protocol,control,model_data,network}.py`, the opt-in `run.py` branch, original AsyncClient/AsyncServerModel, communication/scheduler classes, and shared network/checkpoint-retention contracts. No implementation edits, GPU execution, model forward/backward, real network operation, or broad regression rerun were performed. One container-only standard-library AF_UNIX socketpair check was used to verify the framing finding.

Read-time SHA256:

| File under `src/reference_external/FedOptima/hsfl/` | SHA256 |
| --- | --- |
| runtime.py | `665fb6685a96d3fc22c440a463135803c57c54c597118092bcb7c2859fea3744` |
| protocol.py | `741733b24d158b3fb0e2bb2a62a04dd893c2c5cfb90ae57511196c5a7b810f2a` |
| control.py | `5f7a9ac261a68298b569a725d27c125d491195c7292658f2d554dc4cbbe42059` |
| model_data.py | `d8a7219928b6c64fc689985c2451c06fe6df590180565242439dda9b46d4d43f` |
| network.py | `a5f3f116a6d124bbf0c27728b971d29b6d8d8619597121876b9de0530d7cc9c9` |

## Findings

1. **P1 — timed sockets break the inherited single-recv frame decoder.** `src/reference_external/FedOptima/hsfl/runtime.py:329` sets a timeout on every socket, while `communication/bandwidth_limiter.py:27` reads once with `MSG_WAITALL` and `communication/message.py:70` immediately unpacks/pickle-decodes that result. Python timeout sockets can return a short read despite MSG_WAITALL. Large initial-model and 16 MiB activation frames over the shaped links are realistic triggers; fragmentation can also split the four-byte header. The container-only socketpair check requested four bytes, with the sender delivering two bytes followed by two bytes after 0.1 s, and returned only two bytes. Implement an exact-length read loop that handles EOF and timeout/cancellation without losing the partial frame; audit bytes actually received. The primary agent acknowledged this and is implementing the fix.

2. **P1 — server receiver child exceptions escape the supervisor.** `hsfl/protocol.py:62` inherits `OneToManyCommunicator.run_receiver`; its nested receiver threads at `communication/one_to_many_communicator.py:23` are not wrapped by `MatchedExperiment.spawn`. A truncated frame, EOF, or receive timeout terminates only that child's thread. The experiment error queue remains empty, and `TaskScheduler.put` can wait forever for the missing client's close message. A five-hour run may continue with a lost client rather than promptly reporting failure. Guard the individual receivers, propagate their failures, and wake scheduler/receiver consumers during shutdown. The primary agent acknowledged this and is implementing a fix.

3. **P1 — cancellation can leave the scheduler blocked sending an unread activation.** `hsfl/protocol.py:112` performs a blocking `Connection.send(pickle.dumps(...))`; `hsfl/runtime.py:107` may leave its polling loop as soon as a stop arrives. A concrete race is: scheduler selects an activation and begins serializing its approximately 16 MiB payload; the server sees no pipe bytes yet and exits on stop; the scheduler then starts writing a payload larger than the pipe buffer, with no remaining reader. The normal shutdown joins threads before closing the pipe (`runtime.py:399`, `:415`), reports a shutdown deadline failure, and never saves the final checkpoint even though the requested accuracy/wall stop was legitimate. Use a cancellation-safe local handoff or guarantee that outstanding responses are drained. Closing the pipe only after the join deadline can unwind failure cleanup but does not make this normal-stop path successful.

4. **P1 — an insufficient smoke run is reported completed.** `hsfl/runtime.py:235` requests `smoke_complete` only after at least two evaluations and all ten partial batches; however, `run` at `:495`–`:501` accepts a clean 240-second timeout and publishes completed regardless of those conditions. Slow-client startup/backlog or insufficient evaluation progress can therefore produce `completed=true` with missing required smoke evidence. Assert the required evaluation/partial/update evidence before smoke success; a wall timeout alone must not authorize the fresh main run. The primary agent was notified.

5. **P2 — checkpoint identity collides across distinct experiments.** `hsfl/runtime.py:439` uses only `self.directory.name` as the experiment ID. The default directory is a dated results parent followed by `main` (`:521`), so a later distinct dated experiment ending in `main` has the same identity. `src/utils/na_sfl_artifacts.py:54` treats that collision as a same-experiment replacement and deletes the previous model even if it should remain among the latest five distinct experiments. Use a stable result-relative full experiment path or equivalent unique ID. The primary agent was notified.

6. **P2 — completion is visible before the final artifacts exist.** `hsfl/runtime.py:497` writes completed status before `communication.json`, `summary.json`, and `artifact_manifest.json` are written at `:502`–`:508`. A monitor acting on completed can inspect an incomplete result, and a later artifact write failure changes an already-published success into failure after retention has run. Publish completed only after required artifacts and their audit are available, with an explicit committing/finalizing state during this work.

## Other reviewed behavior

- The original AsyncClient learning loop, server CE/optimizer loop, counter selection, and FedAsync aggregation are reused. The one added `continue` after the label-on-server optimizer update prevents the original branch from falling through to the unrecognized-message error; it does not introduce a replacement learning algorithm.
- The controller uses exact rational comparison for the strict threshold, excludes initial evaluation, requires ten rows, has no round cap, and polls the wall clock independently of arrivals. Completed in-flight client batches remain counted after a stop, as documented.
- Model construction and data iteration reuse the NA architecture, state-loading, partition and seed contracts, with per-client epochs and serialized CPU RNG handling. Asynchronous epochs are correctly distinguished from the global visit-based evaluation index. This review did not independently recompute historical data/model hashes.
- Outgoing tensor snapshots detach and clone onto CPU before enqueue. Global Client/Aux state is detached from evaluation-module state. Final bundled model/optimizer tensors are copied to CPU and finite-checked; exact checkpoint resume is explicitly not claimed.
- Network code changes only owned HTB directions and records sequential streaming rate transitions and cleanup errors. The differing streaming-vs-drained boundary semantics are disclosed.
- The original boolean activation grants do not establish a strict one-frame sender queue bound: multiple grants can arrive while previously granted uploads are still in flight. Local clients block for aggregation after 24 steps, which constrains the active epoch's outgoing work, but the slow-client queued bytes and 45-second drain budget should be checked in actual short training. No unbounded-memory or timing guarantee is inferred from the focused CPU tests.

## Verdict

**Request changes before GPU launch.** Findings 1–4 affect correct startup, failure propagation, expected stopping, or the smoke gate. After changes, run focused tests for fragmented reads/EOF, nested receiver failure propagation, cancellation while a handoff is outstanding, and incomplete-smoke rejection. Then inspect the short actual-training evidence before launching the fresh main run. This initial review does not validate later fixes or claim that the supplied 80-test result covered these integration paths.


## Resolved findings and scoped re-reviews

The independent reviewer confirmed all six original findings resolved before smoke01. Slow-link cleanup then exposed an unbounded pendingSD queue; two RED tests reproduced repeated-permission backlog, and a further RED test reproduced the author post-sendFalse permission race. Scoped reviewer confirmed the oneSD credit and latched permission fix safe for the matched counter protocol (onlyTrue server grants). Protocol13tests and final full379tests pass. Rejected send attempts are labeled separately from all unuploaded local work. smoke02 met all strengthened runtime gates and completed cleanup before fresh main launch. The original finding report above is preserved as history; it does not describe current blocking defects.
