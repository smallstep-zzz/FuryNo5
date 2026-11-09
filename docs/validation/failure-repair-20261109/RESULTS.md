# Shared failure repair — 2026-11-09, server5

Historical218 issue occurrences form5 groups: trace107, evaluator tactic106,
config extraction3, old row admission1, surrogate validation1. Historical records
are preserved; representative verification does not rewrite every failure as passed.

| Shared issue | Change / actual evidence | Remaining scope |
|---|---|---|
| Trace evidence absent | Load under official Profiler,20 completed calls, bounded retries. Three retained EDF probes (Mamba, Llama3.2-3B FP8-source, Pythia1B) passed BF16 oracle and official NPU traces, zero unknown groups. | Clock initialization/short window is a hypothesis; no claim every old107 case was replayed. |
| External lock API drift | Some installed fxbex.settings has lock_path but no npu_lock. TCLMachine now owns canonical lease acquisition/adoption, verifies inherited inode and never unlocks parent's description. Inherited/contended/mismatched-inode tests pass. | No SDK or external package upgrade needed. |
| Tiny DPE evaluator tactic gap | FP32 vector product materialization then reduction avoids unsupported broadcast in ReduceByVe.106 occurrences deduplicated to23 shapes; all officially estimated and EDF-compiled.6 K/N boundary probes plus2 timeout retries passed real NPU/numerical gates. | Only finite initialized BF16 corpus tasks, six observed K/N pairs, M<=32. No global ATen rewrite or nonfinite equivalence claim. |
| Two compile deadlines | Initial90s parallel deadlines exceeded; quiet serial retries succeeded in49.76/55.77s and passed NPU. Tool now retries only deadline failures after draining CPU, with900s bound. | Timeout is not operator-unsupported proof. |
| Training16MiB input failure | Keep strict general JSON bounds; shard-aware index iteration and bounded output shards. Real107-model-source/11,921-key index fit completed in4.03s.10,570 compiler-estimate rows used; disjoint K/N validation log error0.443 vs constant1.193. | This trains an official-cost prior, not hardware latency truth or independent unseen-architecture proof. Model registered outside cache under existing feedback/update locks. |
| GPT2 config / old M=1 admission | Cached GPT2 and distilgpt2 configs now extract correct fused QKV/up/down/o. Current multirow path verified by M=5 and15 retained probes. |35B source remains outside requested20B limit; no config/name spoofing. |

New tiny observations are stored as23 successful official-tool estimates in the
existing workspace, with106 original contexts. Old failed observations remain.
Correction collection is included in future aggregate training history. Repaired
issue groups gain explicit validation scope/evidence in librarian repair history.
Stale training-review failures gain a resolved receipt rather than being deleted.

A base-population tactic experiment did not establish useful improvement
(49.37/53.67s vs ordinary49.76/55.77s, unpaired). Its source stays in Playground;
it is not part of the runtime package. The first replay-tool run exposed a source
path assumption; its interrupted output is retained. The corrected tool is location
independent, has task-local error receipts and overlaps4 compiler subprocesses
while serializing the global EDSL builder; NPU tests remain serial.

Small JSON summaries here retain numerical/coverage/training results. Raw logs,
EDF and traces remain on server5 under /root/TPLMachine/reports/failure-repair-20261109
and tiny-failure-replay-20261109-v2. No HF weights were downloaded, no HF cache was
cleared, no SDK upgrade/reboot/binary analysis was performed. These are feature
probes and corpus repairs, not full-model acceptance claims.
