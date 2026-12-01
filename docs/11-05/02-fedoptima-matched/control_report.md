# FedOptima stopping/accounting policy

2026-11-05 (Asia/Seoul). Task 3 implementation complete; no training or network operation was run by this task.

Files: `src/reference_external/FedOptima/hsfl/control.py`, `src/tests/test_fedoptima_control_cpu.py`.

## Runtime contract

Construct `ExperimentControl(max_wall_s=18000, window=10, threshold=70, samples_per_round=30000, clock=time.monotonic)` and call `start()` immediately before the first model broadcast. Preparation and initial Test evaluation are outside its stopwatch/window. Duplicate start and accounting before start raise `RuntimeError`.

Call `record_visits(client_id, samples)` only after a successful local optimizer step; it returns the cumulative integer total. Client IDs are nonnegative integers and sample counts are positive integers (booleans/floats rejected). Successful in-flight steps can still be counted after stop. There is no 100-round/3,000,000-visit ceiling.

Use one evaluator. `evaluation_due()` returns a bool when visits reach `(completed evaluations+1)*30000`, unless a stop is already requested. `record_evaluation(correct, total, **metadata)` returns a detached row dictionary and rejects an evaluation before its visit threshold, preventing the initial evaluation from entering the window. The method can finish recording a previously started evaluation after stop. Rows have sequential `round`, `trigger_visits`, `actual_visits` at completion, `elapsed_s`, integer `correct`/`total`, Decimal text `accuracy` (percentage), and nested caller `metadata`. Catching up on several thresholds gives sequential rows with the same actual completion visits; the runtime should record trigger/start times in metadata as appropriate.

`poll_stop()` is a nonblocking bool. Runtime watchdog must call it independently of arrivals, e.g. every 0.2 seconds. This module creates no background thread. Elapsed >=18000 requests `wall_time_limit`; full rolling window arithmetic mean strictly >70 requests `rolling_accuracy`. Exact70 and fewer than10 rows do not stop. Timeout wins if the evaluation completes at/after the deadline and no reason was recorded earlier.

Each accuracy and mean is derived from integer correct/total ratios, never rounded displayed percentages or pooled counts. Decimal strings use local precision60; an exact rational guard for the strict comparison prevents recurring Decimal rounding from turning equality into an excess. Caller Decimal precision does not affect the decision.

`request_stop(reason)` returns True only for the first request. First reason wins and `.stop_event` is set; consumers may wait on this event, but must never clear it. The policy stopwatch freezes when stop is first requested. Cleanup duration is measured separately by the runtime. Cancellation before start prevents subsequent start.

`snapshot()` returns a deep detached dictionary with `started`, `elapsed_s`, `total_visits`, `client_visits`, `evaluations`, `latest10mean`, `reason`, `stopped`, and policy settings. `latest10mean` is a Decimal percentage string or None until a full window; the key remains the same when tests configure another window. `snapshot()` also polls the deadline. All state mutations/reads use one reentrant lock; returned rows/snapshots cannot mutate internal state.

## CPU evidence

Execution was confined to the existing container, cwd `/workspace/HSFL/src`:

```bash
docker exec -w /workspace/HSFL/src hsfl-keepalive python -m pytest -q tests/test_fedoptima_control_cpu.py
```

RED: 42 failures with `FedOptima stopping policy is not implemented`, before creating `control.py`. GREEN: 42 passed after implementation. Final expanded verification: **47 passed in 0.12s**.

Coverage includes exact70/strictlygreater, incomplete window, rolling replacement, recurring fraction equality, caller Decimal context, integer counts with unequal totals, 111 evaluations/3,330,000 visits without a fixed cap, no-job exact18000s timeout, preparation exclusion, timeout precedence, trigger/actual visits distinction, 10-thread successful batch accounting, simultaneous evaluation completions, simultaneous cancellation, detached metadata/snapshots, in-flight post-stop accounting, duplicate start, malformed/nonfinite inputs, and backwards/nonfinite clocks. Fake clock tests perform no sleeps. Tests import only the pure module and Python standard library/pytest: no torch/model/GPU/network operations.

The complete repository suite was intentionally not invoked by this worker because the delegated scope prohibits model execution; integration and broader appropriate CPU validation belong to the primary agent. No GPU regression suite was run.
