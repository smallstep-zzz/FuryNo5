# YOLO11 whole-model coarse validation · 2026-11-26

Four complete semantic units cover all369 original operations: stem/C3k2(43),
backbone/SPPF/PSA(136), neck branches(97), all three detection scales/decode(93).
This completes the earlier partial119-call trial; neural calls are now129→4 and
official neural Tasks258→8. Four compiler submissions contain69 public helper
invocations plus native SDK operations, not four single authored TCL functions.

| Matched isolated ABBA | Retained PNG baseline | Candidate |
|---|---:|---:|
| Neural median (40 samples/route) |29.266848ms|13.915718ms|
| Completed predict median (60 samples/route)|69.572547ms|55.006989ms|
| Throughput (six20-request windows/route)|14.794951req/s|21.972515req/s|

Every first call plus three warmups was excluded. Full predict includes
preprocess, NPU, NMS, drawing, PNG and completed files. Separately collected
throughput windows are not inverse latency medians. Neural median fell52.45%;
full-request median fell20.94%; completed throughput rose48.51%.

Candidate SHA256:`b8976f31efccf078982cfa473a740cd0c46eb5c4c016aa163c79bda112695c05`.
Baseline SHA256:`faa78173816835340ae6a54748368cc27c53e774f455166aabd9d30b189e8afa`.
YOLO11n batch1 RGB640, FP32 I/O, fusion8 Single, implicit casts and CPU fallback
disabled. Original ONNX weights and PNG pipeline preserved. Fresh immutable
package reload passed all3 original CPU-reference fixtures at unchanged gates,
confirmed4/4 neural graphs, zero unknown/CPU routes/compiler calls. Its first
admission has2 extra diagnostic Tasks; resident neural count is8. Dataset mAP
was not measured. No tolerance, dtype or SDK upgrade was used.

Generic coarse scalar division now reuses existing FP32 TCL without reciprocal
rewriting. Dynamic denominator, operand order and signed zero are preserved.
Explicit cuts/region maps retain complete independent branches; all four
partitions matched captured CPU results before compilation. Focused CPU tests
and the scalar NPU reproduction passed. Whole consumer acceptance establishes
actual4-unit execution. The same candidate compiled after safely reclaiming an
unopened unrelated archive's file cache, under the unchanged72GB guard. The
original file and failed attempts remain intact.

Actual validated distributions: torch2.10.0+cpu, furiosa-torch2026.4.0,
furiosa-tcc2026.4.1, Python3.11.18. A pre-existing legacy UI interpreter had
2026.4.0 TCC distribution metadata. New-model host profiles pin the already
installed validated worker; nothing was installed or upgraded. Compatibility
outside this environment is unqualified.

[Full FHA receipts, operation ledger and exact experiment scripts](https://github.com/smallstep-zzz/Furiosa-Hug-Anything/tree/codex/whole-model-optimization-policy/docs/validation/yolo11-whole-coarse-20261126).
[Open the measured UI](http://127.0.0.1:8877/?server=3&model=12a8bcbb3d7594eaba21&component=model&entry=forward&step=0&tab=performance).
The UI's separate30-sample run (first excluded) is45.842703ms median, with
confirmed4/4 Task attribution, NPU29.66% and process CPU461.18%(one core=100%).
It is not the matched ABBA comparison. The largest remaining device region is
the complete stem/C3k2 block7.512617ms in a separate profiled request.

FHA point:`3.p_2bdc543fb3ef4866a516ed51`. Both the visible session and this exact
pinned target were acknowledged by FHA. Snapshot1176B, unchanged delta46B,
explicit20 TCL lines2673B. Fetch one needed detail instead of complete graphs.
Large units are now default optimization policy with a current-source preflight
and exhaustive whole-model completion gate, not an opt-in flag. This comparison
qualified relative improvement over the retained baseline, not an absolute GPU
usability target. No HF artifact was published or PR automatically merged.
