# Historical experiment source archive

Original immutable commit: `9696ed3d9bc9a96e83d260a3aded893cd209867b`
Local archive tag: `ibm-pre-refactor-9696ed3`

The listed files were retired from the active working tree after the runtime, evaluation and training entry points were separated. Their original paths and bytes remain available at the archive commit.

Current entry points:

- Serving: `scripts/agent/serve_chat_versions.py`
- Evaluation: `scripts/evaluate/evaluate_models.py`
- Training: `scripts/finetuning/train_models.py`

Old commands and full-source hash manifests belong to the archived revision. Do not rewrite historical manifests to make them match the refactored tree. For exact replay, use the archived code with its original local datasets, models, caches and dependencies. Git does not contain all those assets.

Restore the original tree in a separate worktree (from the repository root):

```powershell
git worktree add --detach ../LLM_IBM_TechSupport_history ibm-pre-refactor-9696ed3
```

Publish the archive tag with `git push origin ibm-pre-refactor-9696ed3` after successful regression tests. The commit is already retained in the repository history.

Archived Python files: 82

| Original path | Git blob |
|---|---|
| `rag_ab_report.py` | `880d01c8afc2625970f20407d80d0b806f4bb95f` |
| `scripts/agent/__main__.py` | `3193e5a71d4cb25e3122e97204b22b31a248e61d` |
| `scripts/agent/compare_v4.py` | `3b69297da2eee251299d05521783b06b2d79e83f` |
| `scripts/agent/evaluate_v4.py` | `80e1298a7aaf2230345726b4b51f6b8918bf0226` |
| `scripts/agent/runtime_v4.py` | `19761951f6827db56f37ca27724a9838d5bc18c9` |
| `scripts/benchmarks/benchmark_contextual_retrieval.py` | `20bbda6945a0ca7267490c09cc777f2e34ede523` |
| `scripts/benchmarks/benchmark_generation_final.py` | `64cfcbbf1d56dbb2a55af2cd84ecaeae90279afd` |
| `scripts/benchmarks/benchmark_hybrid_candidate_k.py` | `78291d39d987a2fbcbe1d849a6b89eac86c0ee8e` |
| `scripts/benchmarks/benchmark_hybrid_dedup.py` | `66bd8145ea6bea8e510132105b6372e985fa97f7` |
| `scripts/benchmarks/benchmark_hybrid_fusion.py` | `44f59b8abbe5da123a2ad1e3a7a5af27e348c5f3` |
| `scripts/benchmarks/benchmark_hybrid_rrf_k.py` | `57e2cac389bcdbb4b2e841e35f7f7e6b102ce203` |
| `scripts/benchmarks/benchmark_hybrid_weights.py` | `e4799e98fb344119bb82d7977d6431dd6531f86b` |
| `scripts/benchmarks/benchmark_judge_error_audit.py` | `da10a549e32dc48fa5c83db54d2384970ceba671` |
| `scripts/benchmarks/benchmark_rag_chunk_expansion.py` | `d3cfbdd723535659827488d750a3871ac342cd6a` |
| `scripts/benchmarks/benchmark_rag_e2e_final.py` | `57f7a7913a7d4bc1602c356420f20f429dcc122b` |
| `scripts/benchmarks/benchmark_rag_judge_ablation.py` | `fffc11c6e12092736704a5cfe9292d9cd71c3750` |
| `scripts/benchmarks/benchmark_reranker_batch_size.py` | `ae476f4771211a17bf7cae5c40e6d4f595dcc789` |
| `scripts/benchmarks/benchmark_reranker_candidate_k.py` | `6fd795ad35bd54191cbd176b6db317618c996d49` |
| `scripts/benchmarks/benchmark_reranker_max_length.py` | `5ce841fd228a327ffe1342b5de018afc64919ede` |
| `scripts/benchmarks/benchmark_reranker_models.py` | `4d895b24cff7b491e2745b0a7d79b996c0171bc2` |
| `scripts/debug/apply_per_document_judge.py` | `b6c930d3586f2bddc56e91e7ccd9151e38922094` |
| `scripts/debug/apply_relaxed_judge.py` | `9d2023aa196ed8b969784eca4b45062de3eba3a8` |
| `scripts/debug/audit_judge_v3.py` | `b381123ef855b4a817b715ff14f01ff658666355` |
| `scripts/debug/compare_judge_modes.py` | `a5b951352fbaf2a3e605e9a6997924b3e69f7c72` |
| `scripts/debug/debug_per_document_judge.py` | `1f8c865eacdc579767b39713ccc0784f0ef0cb87` |
| `scripts/debug/debug_rag_one.py` | `5fc7a25544df0ecaf51d00fa6348e28bb42e44c8` |
| `scripts/evaluate/analyze_stage2_judge_failures.py` | `4d0c37ffe0f604aea61b5d74b2aa39a3b461f60d` |
| `scripts/evaluate/benchmark_training.py` | `4567fc610317123bb698a1430da216c65e40b62e` |
| `scripts/evaluate/compare_models.py` | `4f650ebd1bf79dcc8bdb285d8c7c39b1fdc603d8` |
| `scripts/evaluate/evaluate_answerability.py` | `67f3fa446baaaad6175eee51cd01f9a5074e0d15` |
| `scripts/evaluate/evaluate_c1_lora_qlora.py` | `187185b8b60ac2b8207bdc768fa665be9367938f` |
| `scripts/evaluate/evaluate_evidence_judge.py` | `05b3cb094917dec05beaa740fea3794cb7ace40c` |
| `scripts/evaluate/evaluate_generation.py` | `2a422029f37d4735783e94d820724dec8253525c` |
| `scripts/evaluate/evaluate_judge_cases.py` | `9abc8e5f08803629c49133c56a262d2ce85f5d82` |
| `scripts/evaluate/evaluate_rag_v3_quality.py` | `2dddb6e9a4f003195b70d6066f57c91f0f7c9c82` |
| `scripts/evaluate/evaluate_retrieval.py` | `661ab8aa1b3ae0e87213ef5ce8c070c4b4d38abd` |
| `scripts/evaluate/evaluate_stage2_prompt.py` | `acfe84046f30802c1e554fdfe99baa3aa664eb53` |
| `scripts/evaluate/evaluate_stage2_prompt_fast.py` | `1274898fb7008fac5d1dfd35356ef36d9ad41b13` |
| `scripts/evaluate/evaluate_stage2_prompt_quality.py` | `c07a4aceae691c7a3c44393f218f146661f1e7ab` |
| `scripts/evaluate/evaluate_stage4.py` | `73a48d12db8c9de0b7f0f7838570aed490adb309` |
| `scripts/evaluate/evaluate_with_evidence.py` | `ad0500d71f6119b845e5be9e61b761a19978ae5e` |
| `scripts/evaluate/judge_quality/judge_quality_backup.py` | `c2bc9057b34259fe5f829b1761765a92436a073c` |
| `scripts/evaluate/judge_quality/judge_quality_guard.py` | `21cafed9ea72accf66da3f7afd5c11f891397403` |
| `scripts/evaluate/judge_quality/make_review_sample_v37.py` | `1cd2b032f273717615b3d6b5945081f28446a83a` |
| `scripts/evaluate/judge_quality/review_report_v37.py` | `25cb3955497ca9ebc4c629b9185029ea5ef10faa` |
| `scripts/evaluate/judge_quality/run_judge_v38.py` | `cd3b2fbf2889bdc1a0b338eccc4f5ccecb9fa3fd` |
| `scripts/evaluate/rag_ab.py` | `fd3a15fca1a85fd30614693d94e72266b64ec2af` |
| `scripts/evaluate/rag_candidate_k_experiment.py` | `2f6e9a4cea8c86e414fc6e23c28aea772a0df31e` |
| `scripts/evaluate/rag_failure_analysis.py` | `8b005c797e2cfabfe677b2f5cdb664ce5fdf1952` |
| `scripts/evaluate/rag_generator_final_experiment.py` | `16f538e8b65fc05d36ac262dce03e27eea70a5ca` |
| `scripts/evaluate/rag_gold_chunk_audit.py` | `1e1fa5acb8e12a79c0b463dc14632d71565bbc00` |
| `scripts/evaluate/rag_judge_probability.py` | `569108afd1aa7aa5153fb962918556fb9ac8beaf` |
| `scripts/evaluate/rag_oracle_experiment.py` | `26b6db06f7abe0737dfb0af4055012b403eda57b` |
| `scripts/evaluate/rag_retrieval_trace.py` | `1ba0ddb214cbbc66b6b544266f09532da9729da1` |
| `scripts/evaluate/ragas_evaluate.py` | `e15ac7e89c90fedf8991cf73501897754e4c721f` |
| `scripts/evaluate/replay_stage2_judge_reasons.py` | `733fb1ff7be24d80fc5f47f18d0e13d986db6ee5` |
| `scripts/evaluate/retrieval_diagnose.py` | `505e2d0b101adedaa599c715290e22472623bd3c` |
| `scripts/evaluate/retrieval_stage3_optimize.py` | `c5154c64c494cf7d063783df68bc0542ae017edf` |
| `scripts/evaluate/strict_recheck.py` | `23efde5b67930a94ba9e3e297ca79f3b9d15c0e7` |
| `scripts/evaluate/val106_c1_threshold.py` | `e85408478fc4220a8247f01831af09b580d4e82a` |
| `scripts/finetuning/audit_training_data.py` | `95c824afc919631fad901b8b77083c04ee56fa45` |
| `scripts/finetuning/export_test2_judge.py` | `6e0239c6ef73545f92e7158516cfda6b63cf8d70` |
| `scripts/finetuning/final_eval_preflight.py` | `0659a8c4cecd7e82262fa38d31fe605c537a34c9` |
| `scripts/finetuning/prepare_dpo_pairs.py` | `9f097942004eff5642a5f35c272bfd92d12e5b19` |
| `scripts/finetuning/rerun_base_rag.py` | `62931e857b29d51fd79779c05cb03c9f34c63497` |
| `scripts/finetuning/run_dapt_sft_test1.py` | `5fe23704d3d034bd5f0b7d87a0aa3350319e2abc` |
| `scripts/finetuning/run_data_composition_test1.py` | `0d6ef0e62f30822eb43ccd54f4974abfd1df5c36` |
| `scripts/finetuning/run_data_composition_test2.py` | `a05c282d9a12998c66092f2a448670a77e5cae4b` |
| `scripts/finetuning/run_dpo_test1.py` | `5d46e526f8285a5be8703266db1a681f8b75c404` |
| `scripts/finetuning/run_dpo_test2.py` | `1af9428e6ed846e4e0657b664b0354a5f9dd7fac` |
| `scripts/finetuning/run_final_test.py` | `5abf4d84300ce3492597025b92b4b8ce343109b3` |
| `scripts/finetuning/run_final_test_v2.py` | `40d473c850bda4de28a51976a37c4abc6e194617` |
| `scripts/finetuning/run_generation_prompt_test1.py` | `c2a1e39b5bf762c4e881c45a72408518d5ebd611` |
| `scripts/finetuning/run_judge_reliability_test1.py` | `948efb61b05080341d7b536ab0069372f5c71f77` |
| `scripts/finetuning/run_stage1_experiments.py` | `97f24dd148ee5c741f9dbd739bde0ddeedad3ad5` |
| `scripts/finetuning/run_stage3_test2.py` | `ff5ffec33d42728b4a47c7c191d890665e329cb9` |
| `scripts/finetuning/run_stage3_test3.py` | `7eabac93e2b1cae1459212145e32edb494fbb739` |
| `scripts/finetuning/run_stage3_test5.py` | `8bfc531a1c79f4ff28a0fed65fe38d2d1cebbfa5` |
| `scripts/finetuning/run_stage4_test2.py` | `8e46567a1ebe8f74aebc71d2f70b4f8c5c9555fe` |
| `scripts/main.py` | `69a4dc99bca66fb3cc28be8fcd98e6efa542e222` |
| `scripts/make_rag_case_report.py` | `62269a42d7128797be6575c74c9da12f58ec3da0` |
| `scripts/prepare_lora_stage2.py` | `bd622fccd754abf42e198391a6f4d12db8067b4c` |
