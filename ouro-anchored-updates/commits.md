# Recorded commits

Each `code/` directory preserves the corresponding experiment commit. E01 has source only. The two-H100 study has a separate source revision recorded below. The `orx/*` branches keep that history and are not changed by this record. Runs stay in one [runs](runs) directory when more than one chapter cites them.

| Experiment | Branch | Commit | Run |
|---|---|---|---|
| [E00](experiments/E00/README.md) | `orx/e00-ouro-four-pass-decode-on-kaggle` | [`3daebbaae2f4240364d505828ff5e78323486964fbd47df1d85f4935c898b52d`](https://github.com/SUPERustam/faster_looper/tree/3daebbaae2f4240364d505828ff5e78323486964fbd47df1d85f4935c898b52d) | [ouro-decode-955659d4f3](runs/ouro-decode-955659d4f3) |
| [E00b](experiments/E00b/README.md) | `orx/e00b-chunked-prefill-for-8192-tokens` | [`f2fe4dd0e80dc7439e187eab8da15cff9ec5e3a904d0b8fb1667def9d946024c`](https://github.com/SUPERustam/faster_looper/tree/f2fe4dd0e80dc7439e187eab8da15cff9ec5e3a904d0b8fb1667def9d946024c) | [ouro-decode-436f5ee755](runs/ouro-decode-436f5ee755) |
| [E01](experiments/E01/README.md) | `orx/e01-activation-changes-across-recurrent-passes` | [`64732fff2e39b419e2f26a95b990d6f7bc5c5fb63f1a90bab7654d18d7044d70`](https://github.com/SUPERustam/faster_looper/tree/64732fff2e39b419e2f26a95b990d6f7bc5c5fb63f1a90bab7654d18d7044d70) | Not measured |
| E02–E04 | No branch | Skipped before implementation | No run |
| [E05](experiments/E05/README.md) | `orx/e05-direct-input-pca` | [`0577da86fc7eecf8c0e26eef795b04f702732c9815060333ea8febc476a1487c`](https://github.com/SUPERustam/faster_looper/tree/0577da86fc7eecf8c0e26eef795b04f702732c9815060333ea8febc476a1487c) | [ouro-decode-08e5af800e](runs/ouro-decode-08e5af800e) |
| [E06](experiments/E06/README.md) | `orx/e06-e07-first-pass-anchored-factorization` | [`ac2ab62443ceb771b61a4d9fd2b49b38bc8d2d7d531a0c0e0cd06a3e10c8882c`](https://github.com/SUPERustam/faster_looper/tree/ac2ab62443ceb771b61a4d9fd2b49b38bc8d2d7d531a0c0e0cd06a3e10c8882c) | [ouro-decode-0c32aac3ef](runs/ouro-decode-0c32aac3ef) |
| [E07](experiments/E07/README.md) | `orx/e07-direct-output-weighted-factors` | [`5dc09e805a80eac5b3d3e414e6fbc44ab9385919d5466f253ba2395c96061ab1`](https://github.com/SUPERustam/faster_looper/tree/5dc09e805a80eac5b3d3e414e6fbc44ab9385919d5466f253ba2395c96061ab1) | [ouro-decode-9f4d22340a](runs/ouro-decode-9f4d22340a) |
| [E08](experiments/E08/README.md) | `orx/e08-anchored-pca-pass-sensitivity` | [`def4e2337c20bb46eeffb4599083387a785528f73db7282cd3ab0e43745b5799`](https://github.com/SUPERustam/faster_looper/tree/def4e2337c20bb46eeffb4599083387a785528f73db7282cd3ab0e43745b5799) | [ouro-decode-76ae91915b](runs/ouro-decode-76ae91915b) |
| [E09](experiments/E09/README.md) | `orx/e09-matched-budget-layer-allocation` | [`220e76e4d94ac40c0a01c9277b48b305c9d2b59e87f16c1b8c5b338535be32fd`](https://github.com/SUPERustam/faster_looper/tree/220e76e4d94ac40c0a01c9277b48b305c9d2b59e87f16c1b8c5b338535be32fd) | [ouro-decode-0627a8246b](runs/ouro-decode-0627a8246b) |
| [E09b](experiments/E09b/README.md) | `orx/e09b-nonuniform-allocation-at-mean-rank-64` | [`a3e5d90e5d1e203c2e75708c7d29a88d8250af54bb5c7e60ee27cbefd5237fbf`](https://github.com/SUPERustam/faster_looper/tree/a3e5d90e5d1e203c2e75708c7d29a88d8250af54bb5c7e60ee27cbefd5237fbf) | [ouro-decode-00f1b51e68](runs/ouro-decode-00f1b51e68) |
| [E10](experiments/E10/README.md) | `orx/e10-pass-two-end-to-end-confirmation` | [`93e2515967dc10ab0dff38257ee6a943a43abea12f08f7c1aa0d9d05f85450aa`](https://github.com/SUPERustam/faster_looper/tree/93e2515967dc10ab0dff38257ee6a943a43abea12f08f7c1aa0d9d05f85450aa) | [ouro-decode-f8ee713c46](runs/ouro-decode-f8ee713c46) |
| E05–E10, two H100s | `orx/e05-e10-ouro-matched-inference-on-two-jh-h100s` | `826e24b7f6316896bbf7cc49726794ab6b50bf4cadb2cae229563da850276dce` | [e05-e10-d60g2mcf](runs/e05-e10-d60g2mcf) |

The E06 chapter and the early comparison in the E07 chapter both cite `ouro-decode-0c32aac3ef`. That run compared anchored PCA, output-weighted factors, and the skeleton basis. `ouro-decode-9f4d22340a` is the separate direct-control run on the E07 branch.

Plot and interval scripts that read these files live in [analysis](analysis).
