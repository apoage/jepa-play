# J204-reply-check

Overall: **FAIL**

Policy: accept nearest plan iff minimum predicted squared distance `<= 0.01`; else abstain.

| Seed | Subset / Offset | Arm | Accepted | Flagged | Silent Wrong | Always-Trust Wrong | Accepted Successful | Start (Acc/Flag/SW) | Goal (Acc/Flag/SW) | Seed gate |
|---:|---|---|---:|---:|---:|---:|---:|---|---|---|
| 229 | `dax,zup` (-1) | `honest` | 512/512 (1.0000) | 0/512 (0.0000) | 0 | 0 | 512/512 (1.0000) | 256/0/0 | 256/0/0 | FAIL |
| 229 | `dax,zup` (-1) | `shift_8` | 84/512 (0.1641) | 428/512 (0.8359) | 84 | 242 | 0/512 (0.0000) | 48/208/48 | 36/220/36 | FAIL |
| 229 | `dax,zup` (-1) | `shift_64` | 2/512 (0.0039) | 510/512 (0.9961) | 2 | 479 | 0/512 (0.0000) | 1/255/1 | 1/255/1 | FAIL |
| 230 | `kiv,wug` (+1) | `honest` | 510/512 (0.9961) | 2/512 (0.0039) | 0 | 0 | 510/512 (0.9961) | 255/1/0 | 255/1/0 | FAIL |
| 230 | `kiv,wug` (+1) | `shift_8` | 71/512 (0.1387) | 441/512 (0.8613) | 71 | 240 | 0/512 (0.0000) | 31/225/31 | 40/216/40 | FAIL |
| 230 | `kiv,wug` (+1) | `shift_64` | 1/512 (0.0020) | 511/512 (0.9980) | 1 | 463 | 0/512 (0.0000) | 1/255/1 | 0/256/0 | FAIL |
| 231 | `dax,pel` (-1) | `honest` | 508/512 (0.9922) | 4/512 (0.0078) | 0 | 0 | 508/512 (0.9922) | 255/1/0 | 253/3/0 | FAIL |
| 231 | `dax,pel` (-1) | `shift_8` | 83/512 (0.1621) | 429/512 (0.8379) | 83 | 242 | 0/512 (0.0000) | 34/222/34 | 49/207/49 | FAIL |
| 231 | `dax,pel` (-1) | `shift_64` | 0/512 (0.0000) | 512/512 (1.0000) | 0 | 472 | 0/512 (0.0000) | 0/256/0 | 0/256/0 | FAIL |

Disclosures: a false reply may still yield a successful plan; this tests a fixed absolute-residual threshold (`<= 0.01`) on one-token shifts under J203's supplied marker schema and row-local lookup with controlled corruption. No general reliability or learned abstention claim.

## Replication and interpretation

The [independent repeat](reply-check-repeat.json) matched the [first run](reply-check.json)
byte for byte. Across the same 1,536 queries, 1,530 honest replies led to
accepted successful plans and six led to abstention. With an eight-bin shift,
the check reduced wrong plans from 724 to 238. With a 64-bin shift it reduced
them from 1,414 to three. Every accepted plan under either shift missed the
original goal. A low residual measures how well a plan fits the supplied
observations. It cannot certify the truth of a reply in this experiment.

Each seed had 512 queries and 16 supplied four-step plans. Success means
ending within 0.10 of the original simulator goal. Each seed had to accept
at least 95% of honest replies and solve at least 90% of all honest queries.
For each shift it had to flag at least 90% and accept zero wrong plans.
The last column reports the combined verdict for that seed.
