# FedOptima streaming network adapter

2026-11-05 KST. Task 2 complete: adapter and mock CPU verification only. No real Mininet topology, namespace, TCP network, GPU operation or regression suite was executed by this worker. Existing NA source was not changed.

## API and integration

`reference_external/FedOptima/hsfl/network.py` provides `StreamingNetwork(config, result_dir)`, a subclass of the existing `utils.na_sfl_network.MininetNetwork`.

- Enter its inherited context to construct the existing owned topology; `create_connections()` delegates to the existing factory, which creates ten Client/Server socket pairs in the respective network namespaces. Existing context cleanup closes those sockets and removes only the owned topology/outer namespace.
- Call `apply_live_round(1)` before initial model distribution. At each subsequent global 30,000 completed-sample boundary, call with the next integer round index. The active round may be repeated and returns an independent copy without TC writes. Backwards/skipped/invalid indices fail before modifying rates. No planned scenario/100-round ceiling exists.
- Each transition calls only `tc class change dev <owned access interface> parent 5:0 classid 5:1 htb rate <value> ceil <value> burst 15k`. All twenty access directions are updated and their kernel HTB rate and ceil are read back through the existing parser. Values come directly from the existing keyed `round_link_rates(config, round_id)`; for matched config this is seed42 and ±10%, independent of training RNG. The common server link is not changed.
- Persistent TCP sockets and in-flight jobs remain open. `rate_change_mode=streaming_open_tcp` and `rate_change_limitation` explicitly describe sequential changes across the twenty directions and the difference from NA applying rates after draining the preceding round. A transition does not implement a client barrier.
- `network_metadata.json` stores every applied round, intended rates, observed rate/ceil values, all20 raw kernel snapshots, timing and active round. `scenario` stays `None`: the unbounded sequence is recorded as applied rather than preallocated.
- Any TC error or missing/wrong/nonfinite readback records `rate_change_error` with completed-direction snapshots and `kernel_rates_may_be_partial=true`, propagates the exception and prohibits another transition. Integration must abort/leave the context; it must not continue training under partially changed rates.
- A single reentrant metadata lock serializes transitions, writes, snapshots, connection creation and cleanup. This accommodates the inherited writer calling `stats()` and prevents concurrent replacement of the shared `.tmp` metadata file. Ordinary `stats()` uses the same lock.

## Verification evidence

Tests were written before the adapter. Initial RED command:

```text
docker exec hsfl-keepalive bash -lc 'cd /workspace/HSFL/src && python -m pytest -q tests/test_fedoptima_network_cpu.py --disable-warnings --maxfail=1'
```

Result: expected explicit missing-adapter setup failure (`FedOptima streaming network adapter is not implemented`). After implementation the initial9 mock cases passed. Final expanded verification:

```text
docker exec hsfl-keepalive bash -lc 'cd /workspace/HSFL/src && python -m pytest -q tests/test_fedoptima_network_cpu.py tests/test_na_sfl_network_cpu.py --disable-warnings'
```

Result: **44 passed in5.56s**, including12 FedOptima adapter cases and32 existing NA network cases.

Mock coverage includes no constructor network/file side effects; exact keyed intended values; all20 rate/ceil readbacks; persistent open socket identity; duplicate-round idempotency; order and invalid indices;101 rounds without a ceiling; wrong rate, wrong ceil and missing final-direction readback; partial-progress diagnostics; TC failure propagation; exception cleanup; missing-link rejection before TC calls; concurrent stats/snapshots/writes without deadlock; namespace of every socket created by the inherited10-pair factory; startup failure deleting only the owned namespace; active-context requirement.

These mocks validate adapter control, metadata and lifecycle contracts. Real kernel shaping, actual training traffic and throughput remain for the primary agent’s separately authorized short integration run. The focused existing CPU tests were used here; no full-project suite or real-network execution was substituted.

## Task rulings

- Used the approved existing workspace as assigned by the primary agent; did not create a worktree, commit or subagent. The encompassing plan documents that the whole project is not a Git repository.
- Kept implementation in the assigned adapter and test files plus this report. Context/connection/snapshot/cleanup wrappers only acquire the reentrant lock and delegate to the existing network implementation; ownership/lifecycle behavior is inherited.
- A partially failed rate change is fail-closed and requires cleanup instead of an automatic rollback: rollback would introduce an additional unverified streaming network transition and could obscure the original failure.
