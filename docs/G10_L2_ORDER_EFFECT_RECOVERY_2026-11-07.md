# Swin-T L2/t007: rejected residency measurement

## Failure and scope

The formal controller stopped on `swin_tiny_patch4_window7_224/L2/t007`
after the original L2 quality gate rejected an order effect of **+4.79%**,
outside the unchanged **±3%** limit. The original summary remains
`FAIL_CLOSED`. The runner finished its initial reference and neutral L2
passes, waited at the campaign gate, and was terminated during cleanup.
No `TRIAL_BEGIN`, `CAMPAIGN_WORK_BEGIN`, `SITE_FLIPPED`, or `CACHE_FLIPPED`
event occurred. This is not a measured DUE, crash, SDC, or completed trial.

The preceding attempt was separately rejected for a positively identified
foreign compute process on GPU 0 and had already been archived under
`environment_rejected/attempt_000`. There was no continuous occupancy record
for the subsequent +4.79% rejection. Its cause therefore remains unconfirmed;
the preceding co-tenancy observation alone does not prove its cause.

The failed map contained 1,884,583,663 residency periods and a roughly 14 GiB
binary, compared with approximately 1.37 million periods in each control
below. Its generation and processing also explain the long apparent pause
before the quality rejection was reported.

## Fixed auxiliary controls

The existing `diagnose_l2_quality.py` was used without modification, in its
fixed order: pristine, candidate, pristine, candidate. Each run used all
10,000 frozen images, the original probe parameters and all original quality
checks. The auxiliary runs injected no GPU faults and do not substitute for
the formal observer, address mapping, residency measurement, or fault trial.

| Control | Order effect (%) | In-gap share (%) | Quality checks |
| --- | ---: | ---: | --- |
| Pristine 0 | -0.00006293 | 0.0039288 | All passed |
| Candidate 0 | -0.00006051 | 0.0038825 | All passed |
| Pristine 1 | -0.00006162 | 0.0038911 | All passed |
| Candidate 1 | -0.00006248 | 0.0038767 | All passed |

The candidate SHA-256 is
`7346a42cbadbb5cfb3c7278e6248be1c8c822b71d67149ae06d3338f995003a7`.
The original Host mask changes 11 DRAM bits and zero SRAM-visible bits.
The original GPU seed is `12373675489917825846`.

A read-only occupancy sampler collected 229 snapshots during these controls.
The GPU 0 rows contained only the four diagnostic runner PIDs. Sampling every
two seconds cannot exclude interference shorter than the sampling interval.

## Recovery contract

The user's request to repair and continue is applied as one manual recovery
of this rejected measurement, after the fixed controls all passed. This
does not introduce automatic retries of arbitrary order-effect failures.
Another such failure still stops the controller for inspection.

`prepare_resume.py` first verifies all 2,910 existing result hashes, the five
frozen configuration hashes, the Host record, the original summary, all
control evidence hashes, and the full original GPU storage inventory. It
then renames the rejected attempt into `order_effect_recovery/rejected_attempt`
without editing its files. A certificate records the original-to-archived
path mapping; embedded original paths in archived JSON files are retained.

The normal controller must reconstruct the same candidate from its frozen
Host plan and use the same GPU seed. It must acquire a fresh observer map
and residency map and pass every unchanged GPU gate before injecting faults.
New process addresses and physical fault locations are not claimed to be
identical to those of the rejected process. No completed scientific trial
is rerun to select a favorable outcome.

`resume_with_audit.py` continues only the pending Swin-T and ViT models using
the existing remaining-model wrapper. It adds a read-only GPU 0 occupancy
log under this recovery directory. This log does not decide outcomes, change
fault probabilities or thresholds, or stop any other user's process. The
underlying runner, GPU injection code, frozen trial inventory, and BER values
are unchanged. The wrapper retains the final full evidence validation.

All recovery scripts, certificates, and audit logs are under:

`artifacts/g10_host_gpu/trials/swin_tiny_patch4_window7_224/L2/t007/order_effect_recovery/`

The auxiliary measurements are under the adjacent `l2_quality_diagnostic/`.

## Observed recovery result

The fresh formal attempt `run_L2_gpu0_1794103236473177577` passed all original
gates and produced `G5_CAMPAIGN_VERIFIED`, with zero lost observer events.
Its L2 order effect was **-0.00006356%**, and its in-gap share was
**0.0039354%**. The fresh plan applied 175 GDDR sites and 1,752 L2 cache
sites. The trial completed all 10,000 images with **81.15% Top-1**, classified
as `SDC_TOP1` by the existing outcome rules.

`check_resumed.py` verified the new result's evidence hashes, original
candidate and seed, unchanged Host plan, unchanged production workflow,
unchanged five frozen configuration files, and all **2,910** previous result
hashes. The verification record is `order_effect_recovery/resumed_verification.json`.
The formal controller then continued to the next registered trial.
