# Executed IU radiograph retrieval benchmark
Run: https://github.com/JLondon11/AppliedML/actions/runs/49994400783
Artifact: https://github.com/JLondon11/AppliedML/actions/runs/49994400783/artifacts/17087589454
Artifact SHA256 reported by GitHub: 9f1ac114448752ee0dba3fbd0300d0889740248fd0be82e0b35aa6ecdce92e5e

Original NLM Open-i archives downloaded and gzip checks passed. Report-disjoint split: 3056 training, 764 test. No zero test text vectors.

| Model | Recall@1 | Recall@10 | MRR |
|---|---:|---:|---:|
| Ridge | 0.002617801047120419 | 0.01963350785340314 | 0.012458013685082711 |
| Mean | 0.0013089005235602095 | 0.013089005235602094 | 0.009445599164347483 |
| Random | 0.002617801047120419 | 0.014397905759162303 | 0.010241035598637956 |

Source: executed job 154105467141 stdout. Ridge retrieves 2 exact paired reports at rank 1 and 15 within rank 10. Absolute performance is poor. Exact report retrieval penalizes semantically equivalent reports; patient independence, clinical correctness and free-text generation are not established. Artifact contents require independent inspection before manuscript integration. This is a scoped baseline, not application-level certification.
