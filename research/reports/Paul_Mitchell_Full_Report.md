# Evaluating Message Identity, Timing, and Temporal Context in Benign-Only CAN Bus Intrusion Detection

Paul Mitchell | William & Mary | CSCI 710 Research Project

**Abstract.** This study compares five reconstruction models for detecting intrusions on a Controller Area Network (CAN). Each configuration was fitted and calibrated on benign traffic from Car Hacking and ROAD separately, with three seeds per dataset. Categorical identifier reconstruction gave the highest mean attack-window recall on Car Hacking (94.42%) and ROAD (31.38%), with clean false-positive rates of 0.85% and 13.73%, respectively. Adding timing to the numeric-ID sequence model increased fuzzing recall by 0.72 percentage points on Car Hacking and reduced it by 11.46 points on ROAD. Two field-level experiments examined why some targeted attacks remained difficult. A joint byte model detected 43 of 43 coolant target frames in one original capture, compared with zero detections by a control with the same fitted bit marginals. The joint model raised no alarms in 44,367 matching clean observations. The frozen reverse-light score detected nearly all target frames, but on the long drive any global cutoff meeting the four recall requirements would flag at least 76 of 7,245 legitimate ON frames, above the 1% allowance of 72. The whole-detector recall and F1 goals remained unmet.

**Index Terms.** Automotive security, CAN bus, anomaly detection, benign calibration, reconstruction, false alarms.

## I. Introduction

An in-vehicle CAN intrusion detector has to distinguish suspicious traffic from normal changes in vehicle operation. Reconstruction models flag inputs they reproduce poorly. An unfamiliar legitimate drive can raise errors, while a change to one field can contribute little to a window score. This study evaluates passive alarms on recorded CAN traffic, not sender authentication or live prevention. ROAD's original attacks were collected on a dynamometer; its clean tests also include road drives.

The research proposal compares three modeling choices: using a recurrent sequence encoder, reconstructing message identity categorically, and adding explicit interarrival times. A dense autoencoder and four gated recurrent unit (GRU) configurations provide the comparison. The dense model retains frame order through fixed input positions; the GRUs model the window recurrently. The study started with Car Hacking [1] as the primary evaluation and used ROAD [2] to check whether comparable findings reappeared after separate fitting and calibration. ROAD broadens the observed attack and benign operating conditions, including targeted fabrications and on-road clean recordings.

**RQ1.** Relative to dense reconstruction, how does attack recall change across the four GRU configurations when each uses the same benign calibration rule? The proposal's 1% target applies to calibration. We report achieved test false positives separately, since they differ across fitted models.

**RQ2.** How do the observed effects differ for overt injection and subtler targeted fabrication or derived masquerade?

**RQ3.** Which comparable findings reproduce after fitting and calibrating separately on the second dataset?

The contribution is an empirical configuration comparison followed by two exploratory diagnostics. They ask whether a joint byte distribution retains coolant evidence lost by independent bits, and whether any cutoff on the frozen reverse-light score can satisfy the stated recall and clean-alarm requirements. These controls explain particular failures. They do not introduce a generally validated detector.

## II. Related Work

CANShield combines autoencoders across decoded signals and temporal scales [3]. X-CANIDS uses decoded field errors for detection and interpretation [4]. xNIDS examines explanations when network-detector inputs depend on each other [5]. These motivate checking what drove an alarm, rather than equating a positive window with detection of its manipulated field.

Blevins et al. benchmarked four timing detectors on ROAD [6]. Chevalier reported all 43 coolant detections using a symbolic monitor learned from the attack logs [7]. The PIRD preprint reports strong targeted-attack recall with false positives, using per-ID windows and per-capture ROAD residual fitting, and also examines a global-threshold extension [8]. Detecting these targets or observing a recall-alarm tradeoff is therefore not itself new.

The present focal tests instead match the two coolant scores' bit marginals and test simultaneous recall and clean-state constraints for one frozen reverse-light score. Different fitting, scoring units, and cutoffs prevent numerical rankings against the cited studies.

<!-- page -->

## III. Data and Evaluation Protocol

### A. Datasets and Split Construction

Car Hacking contains logged vehicle traffic with injected frames labeled by the dataset provider [1]. The four families are DoS, Fuzzy, Gear, and RPM. The benign data was partitioned into contiguous 60%, 20%, and 20% ranges for fitting, calibration, and clean testing. Attack captures were used for testing. The preparation removed a documented shared tail after large end-of-capture gaps in the attack logs. That removal addresses one known artifact. Timing findings remain tied to the saved preprocessing and capture characteristics.

ROAD contains original fabrications, derived masquerades, fuzzing, and ambient recordings [2]. The fixed split used seven benign captures for fitting and two for calibration. The 32 test captures consisted of three clean captures and 29 attack captures: three fuzzing, 13 original fabrication, and 13 derived masquerade. The clean holdout contained one dynamometer capture and two on-road captures. Fitting and calibration used dynamometer captures. Across all 41 selected captures, fitting, calibration, and testing contained 11,434,857, 1,996,476, and 13,984,650 frames, respectively (41.71%, 7.28%, and 51.01%). Four accelerator recordings lacked the metadata needed by the labeling rule and were outside the comparison.

An original ROAD attack was scored using the published interval and matching frame metadata. Both an interval match and a frame match were required. Derived masquerades share source lineage with originals and form a separate stress population. Original19 includes all three clean captures and all 16 original attack captures. Full32 adds the 13 derived captures. For the aligned results, any window spanning an internal source gap greater than one second is invalid. This removes 22 clean windows and leaves the recorded attack-window denominators unchanged. Table S5 shows how the historical and aligned populations relate.

### B. Features and Model Configurations

The input window contains 64 consecutive frames with a stride of 32 frames. Windows stay within one capture and partition. The common continuous input is the eight payload bytes and data length code (DLC). Scaling and the known-ID vocabulary come from benign fitting traffic; unseen IDs map to a reserved index. Numeric-ID configurations use a standardized vocabulary code. ID and Combined instead use a learned 16-dimensional embedding and reconstruct the original same-position identifier as a categorical target.

Timing and Combined include the elapsed time since the previous bus frame and the previous frame with the same stored identifier. Both use log(1 + interval) before fitting-based standardization. History is established within a partition before windowing; boundary cases and equal timestamps can both yield zero. ROAD stores microsecond timestamps but reports hardware accuracy of 100 microseconds [2]. Its filler identifiers can combine original IDs, limiting the physical interpretation of same-ID intervals.

Dense uses widths 640, 128, 64, 32, 64, 128, 640, with ReLU and dropout 0.1 after each hidden layer. The GRUs use a 128-unit encoder and decoder and a 64-unit tanh latent projection repeated at all 64 decoder steps. State resets per window. All principal fits used Adam for 30 epochs, learning rate 0.001, weight decay 0.00001, and batch size 256. Seeds 42, 43, and 44 used identical partitions; the last epoch was saved. The score is continuous mean squared error, plus 0.2 times mean ID cross-entropy for categorical configurations. Timing changes the errors being averaged. Categorical reconstruction changes both inputs and loss.

[[MODEL_TABLE]]

### C. Operating Point and Units

For each run, we set the cutoff to the empirical 99th percentile of its benign calibration scores, using the higher quantile convention. A score must exceed the cutoff to raise an alarm. The cutoff stays fixed during evaluation, and the clean test false-positive rate (FPR) depends on the configuration and capture.

A test window is positive if at least one frame is labeled as an attack. Window recall and F1 use these window labels. Clean FPR uses standalone benign recordings; aggregate FPR also includes background from attack captures. Average precision (AP) measures ranking across cutoffs. Family-macro recall weights families equally; pooled window recall weights each positive window equally. Overlapping windows can share a labeled frame. Later focal comparisons report alarms per matching target-field frame and are kept separate from window metrics.

<!-- page -->

[[FIG1_WIDE]]

## IV. Results of the Proposal Comparison

### A. Configuration Effects and Clean Burden

Figure 1 places recall and achieved clean FPR on the same axes, with the three seeds shown separately. ID had the highest mean attack-window recall on both datasets. Compared with Dense, its mean recall increased from 39.48% to 94.42% on Car Hacking and from 3.11% to 31.38% on ROAD. Clean FPR rose from 0.41% to 0.85% on Car Hacking and from 0.83% to 13.73% on ROAD. Only the leading configuration repeated; the full recall ordering differed. These comparisons have different achieved FPRs and the mean ordering need not hold for every seed.

Sequence increased mean recall over Dense on ROAD and decreased it on Car Hacking. Combined had lower mean recall than ID on both datasets, and Timing had lower pooled recall than Sequence on both. Differences in input width, objective, and capacity limit these findings to comparisons of trained configurations. The ID comparison includes both the embedding and the corresponding categorical objective.

[[PROPOSAL_METRICS_CH]]

[[PROPOSAL_METRICS_ROAD]]

On ROAD, ID's mean clean FPR was 10.40% on the dynamometer benign-anomaly recording, 0.41% on the road diagnostics recording, and 15.72% on the longer road recording. The two road captures therefore had markedly different behavior under the same configuration and calibration procedure. Recording context is relevant, but the capture breakdown alone cannot tell which inputs caused individual alarms.

### B. Detection by Attack Family

The Car Hacking ID configuration detected Gear and RPM windows at mean rates of 82.49% and 99.35%, respectively. Combined detected 3.68% and 2.55% in the same families, despite detecting nearly all Fuzzy windows. The distinction between overt and targeted outcomes is therefore configuration dependent.

ROAD shows an even wider spread. For ID, original correlated-signal recall averaged 59.88%, compared with 0.42% for original reverse-ON recall. Fuzzing averaged 94.48%. Original fabrication recall pooled over its positive windows was 30.39%, while derived masquerade recall was 31.08%. The two pooled figures conceal very weak target families and coexist with 13.73% clean FPR. The later aligned reference retains the original and derived counts separately in Table V.

<!-- page -->

## IV. Results of the Proposal Comparison (continued)

### C. Cross-Dataset Findings

The predefined Car Hacking Fuzzy versus ROAD fuzzing comparison tests whether the timing contrast has the same direction on both datasets. The mean window recall for Timing versus Sequence increased from 99.243% to 99.958% on Car Hacking and decreased from 94.962% to 83.506% on ROAD. The direction was the same within each dataset for all three paired seeds. The Combined-versus-ID contrast also reversed, from +0.285 to -19.462 percentage points. Figure S1 gives the Timing-versus-Sequence contrast. These results show that apparent benefits of adding timing did not reproduce uniformly under separate fitting and calibration.

ID also led mean recall for Gear and RPM on Car Hacking and for pooled original fabrication on ROAD. Different vehicle signals limit direct comparison. A separate check within ROAD examined how construction of the derived traces changed timing inputs. All 13 original/derived pairs aligned by elapsed time and frame content. Of 30,728 retained frames positive in both versions, 30,721 had different stored same-ID intervals. Median signed changes per pair ranged from 7.017 to 73.946 ms. Exact inequality counts can include small arithmetic differences; the medians convey their typical scale. This input comparison does not establish which changes drove model alarms.

### D. Episodes, Delay, and Cost

Historical attack episodes group positive frame timestamps whose adjacent gaps are at most one second. A hit requires a flagged window containing a positive timestamp from that group. This yields 1,200 groups on Car Hacking and 29 on ROAD, not independently annotated physical events. Combined seed 42 detected all 29 ROAD groups, with hit-only median delay 0.055 s and p95 2.038 s, despite aligned Full32 window recall of 33.11%. Delay runs from the first grouped positive to the first qualifying window end. Missed groups have no delay and are reported separately.

The historical clean episode count joins overlapping or touching flagged window supports within a clean capture and uses elapsed capture time as exposure. A later aligned diagnostic joins flagged window ends within one second inside source continuity runs and uses valid-window time as exposure. Its occupancy is the fraction of this exposure covered by flagged windows. Table VI uses the aligned convention. Keeping rates and occupancy together helps distinguish repeated bursts from a sustained alarm. Rates from the two conventions can differ substantially on the same capture.

The historical Combined seed-42 ROAD model had 159,974 parameters; its CUDA median and p95 batch-one forward latency were 3.245 ms and 4.324 ms. Forward timing excluded capture, feature extraction, buffering, and response. The original Car Hacking runs used CPU and the ROAD runs used CUDA. These measurements document relative model costs within their environments. They do not establish an embedded deadline or a controlled comparison of CPU and GPU speed. Appendix A includes all-run timing, delay, and alarm summaries.

## V. Engineering Decisions on ROAD

The engineering trials inherited the Combined ROAD checkpoint at seed 42 as a fixed reference. The original records document reuse of that checkpoint but do not show a prespecified seed-selection rule. ID still had the highest mean recall across the three proposal runs. The Combined checkpoint detected 365 of 483 original fuzzing windows, 10 of 86 original coolant windows, and 84 of 6,259 original reverse-ON windows. Its six-family macro recall was 35.11%. Tables IV to VI report its aligned results.

[[ALIGNED_COHORTS]]

[[FAMILIES]]

[[CLEAN_BURDEN]]

<!-- page -->

[[TIMELINE_LEFT]]

### A. Why the Project Moved from Context to Targets

The ROAD evaluation results guided the engineering choices below. Model fitting and cutoff calibration continued to use benign traffic. Whole-detector acceptance required over 70% original six-family macro recall and over 70% pooled recall and F1 on both Original19 and Full32 at one frozen operating point. The later 020 component gate required over 70% in each original and sustained ON/OFF target group, with at most 1% clean crossings in every capture-state stratum. These engineering criteria are distinct from a deployment alert budget.

Figure 2 follows the decisions from the proposal benchmark to the final cutoff test. The first comparison asked whether the original score diluted useful evidence. It took the maximum of payload, ID, and timing errors after scaling each by its benign-fitting 99th percentile. Across three seeds, this fixed rule increased Combined ROAD mean original-family macro recall from 33.09% to 39.60% and mean clean FPR from 12.83% to 16.90%. Acceptance required higher original-family macro recall in all three seeds with no increase in clean-window FPR or alarm occupancy on any standalone clean capture. The candidate failed because its recall gain came with more alarms on clean traffic.

Experiment 001 tested nine predictive runs on all 32 ROAD captures. On Original19, F1 ranged from 7.82% to 10.34%, below the fixed reference at 20.41%. The raw-input runs were in alarm for 99.04% to 99.96% of the long clean drive. Among the decoder-assisted runs, the highest occupancy was 98.95%. The decoder's development overlapped the evaluation recordings, so we treat its results as diagnostics.

Experiment 006 checked whether the score reacted to the target itself. Neither the joint nor the projected-bit model flagged any of 13,551 target frames from the weak families. The joint model still detected 207 positive windows through alarms on other frames within them. It failed the whole-detector targets and the requirement to improve recall in a weak family without worsening F1 or false-alert burden.

Experiment 009 combined predictive scores with warnings for insufficiently represented inputs. This rule reached 83.77% original-family macro recall, 91.42% clean-window FPR, and 19.19% Full32 F1. Its alarms matched the warning-only rule, so the high recall did not establish useful detection by the predictor. A counting check then examined repeated clean bit/state occurrences represented in fewer than two selected fitting captures. With all fitting rows counted, only 95,321 of 1,377,119 such occurrences (6.92%) met the support requirement of 32 rows across at least two captures. This measured support coverage, not corrected predictions, and gave little reason to expect denser sampling alone to fix the alarms. Experiments 012 and 013 then narrowed the analysis to specific targets and 22 cases drawn from the 32-capture census. Those cases guided the choice of comparisons. Rates still came from the full relevant populations. Appendix B records the intervening pretest, negative, and incomplete trials.

Experiment 018 changed only the target value within each frozen context and asked which value scored as more anomalous. The full predictor ranked the forged value as more anomalous in all 13,508 reverse-light pairs, while both the full predictor and the factorized prior ranked it as less anomalous in all 43 coolant pairs. These rankings can be checked independently of a cutoff. They motivated a dependence test for coolant and a separate check of reverse-light alarms during legitimate operation.

<!-- page -->

### B. Coolant: A Matched Test of Byte Dependence

Experiment 019 fitted a categorical distribution to one coolant byte using 256 evenly spaced matching observations from each of seven benign fitting captures, or 1,792 total. This retained sample gives equal weight to each capture. For byte value y with count n(y), its probability was (n(y) + 1/256) / (1,792 + 1). The control took the product of the eight exact bit marginals from that distribution. Both scores were negative log probabilities. Each arm froze its own strict 99th-percentile cutoff using the same two complete benign calibration captures. Appendix A specifies the fields, sampling, and pairing.

[[FIG_COOLANT]]

Joint scoring detected all 43 target frames from one original capture, including the 33 nested sustained targets. They repeat one maximum-value condition, byte 255. The matched bit control detected none. The joint score assigned a higher score to the labeled attack value in all 43 pairs, versus none for the control. This comparison is independent of cutoff choice. At the frozen joint cutoff, an alarm is exactly equivalent to a byte value absent from the selected fitting sample. Calibration produced 0/8,346 joint crossings and 50/8,346 control crossings, despite the shared quantile rule. Across 44,367 matching observations in three clean captures, the joint score produced zero crossings and the control produced 99. A separate raw replay reproduced fitting identities, calibration, and counts. Each bit position took the value 1 in the selected benign fitting sample, but byte 255 did not occur in that sample. The independent-bit product cannot retain that absence. The result supports this simple joint-pattern check on these recordings.

### C. Reverse Light: False Alarms in the ON State

Experiment 020 reuses the frozen logistic predictor from 007 and subtracts the fitted marginal negative log probability from its contextual negative log probability. This prior-relative score differs from the full-predictor score in 018. A larger difference means the context makes the observed bit less plausible relative to its fitted marginal. The cutoff came from 83,447 matching observations in the two original calibration captures. It detected 5,476/5,476 OFF and 7,986/8,032 ON targets. Sustained counts were 5,174/5,174 and 7,685/7,731; these lie at least one second after the interval's first labeled attack frame. The ON attack captures also had 5,740 crossings among 19,115 matching background-labeled observations. Those alarms are distinct from standalone clean alarms and do not count as target hits.

The same cutoff raised alarms on 9 of 9, 774 of 3,579, and 2,657 of 7,245 legitimate ON observations across the three clean captures. Every clean ON stratum failed the component's 1% gate, while each OFF stratum passed. Legitimate ON accounted for 10,833 of 443,525 matching clean frames (2.44%) and 3,440 of 4,902 component crossings (70.18%). The long drive's pooled ON-plus-OFF rate was 0.98% at the frozen cutoff, which would conceal the ON failure if used as the only reported measure. A separate raw replay reproduced the counts.

The calibration set contained 5,439 ON observations. More than 99% came from one dynamometer capture. Every clean observation in the replay had a resolved score, so the alarms reflect the score's treatment of legitimate ON traffic. The concentration of calibration observations in one capture leaves open which aspects of ON traffic caused the model difficulty.

### D. Checking Input Coverage Before Retuning

Experiment 021 compared the inputs for 10,833 legitimate and 8,032 forged ON observations. It found no exact matches between the two groups. The inputs include continuous ages, so a difference in a single age can make two otherwise similar observations distinct. Examined one input at a time, fewer than 0.03% of the checked ages on either road capture fell in age bins absent from both fitting and calibration. Coverage of the full input combinations remained unresolved. The next experiment tested whether any cutoff on the existing score could meet both requirements.

<!-- page -->

[[FIG_REVERSE_WIDE]]

### E. A Bound on Single-Cutoff Adjustment

Experiment 022 kept the score and observed populations fixed. The recall condition inherited from 020 required strictly more than 70% in each of four groups: original ON and OFF targets and their sustained subsets. For a group with N positive target frames, the minimum required hits are floor(0.7N) + 1. Sort the scores in descending order and take the score at this required-hit rank. An alarm requires a strict crossing, so a feasible cutoff must be below the smallest of the four rank scores. The sustained ON group set the limit at approximately 2.3961. Table S7 gives all four ranks.

The replay reproduced the 020 clean counts at the frozen cutoff, then counted clean scores at or above the limiting rank score. These scores would trigger at every cutoff low enough to satisfy recall. On the long drive, at least 76 of 7,245 legitimate ON observations would trigger, exceeding the allowance of 72. The small dynamometer group also exceeded its ON limit, at 4 of 9. The corresponding minimum for the diagnostics drive was 19 of 3,579. The bound yielded no unavoidable OFF alarms. Pooling ON and OFF brings the bound below 1% in all three captures, even though two ON groups exceeded their own limits (Fig. 4).

The long-drive bound is 1.049%, only four frames above the integer allowance. The conflict is within ON, so a separate shared ON cutoff would not resolve it. This is an exact incompatibility on the observed population and stipulated gates, not an estimate of the improvement needed on future drives. The calculation uses labeled evaluation data to rule out cutoffs, not to select an operating point. A different score or decision rule would need its own calibration and evaluation.

## VI. Discussion and Limitations

The coolant result supports retaining joint-byte information that the tested independent-bit score loses. Reverse light separates pair preference from acceptable alarms. The prior-relative 020 score assigned greater anomaly to the labeled attack value in 13,438/13,508 pairs at the comparator context and 13,430/13,508 at the injected context. Its ordering was near-perfect, unlike the perfect full-predictor ordering in 018, yet it still alarmed frequently on legitimate ON traffic. Combining either component with the whole detector would require a separate test across clean operating states and on reserved recordings.

The datasets differ in vehicle provenance, attack mix, exposure, and recording conditions. Models were fitted separately, so the study provides evidence about whether the comparison repeats in each dataset. The three seeds measure variation across fits on the same splits. The Car Hacking benign holdout lasted about 101 seconds, making its hourly false-alert rates sensitive to a small number of events. Repeated use of ROAD for development and the shared lineage of derived captures limit the evidence for new drives or vehicles.

The follow-up did not produce a combined detector that met the engineering targets in Section V. It identified a loss of coolant evidence under the independent-bit score and an incompatibility between the reverse-light score's recall and clean-state requirements.

<!-- page -->

## VII. Conclusion

Categorical ID reconstruction gave the highest mean recall on both datasets at the observed cutoffs, while its false-positive rate rose sharply on ROAD. Attack-family results showed how high fuzzing recall could coexist with frequent misses on targeted attacks. The two timing-related fuzzing comparisons reversed direction across datasets, even with the same calibration procedure.

The engineering work found a representation change that recovered the coolant target in one capture. It also ruled out a single cutoff for the frozen reverse-light score under the observed conditions. These findings narrow the next research question to whether better target evidence can be integrated without raising alarms during legitimate operation. Whole-detector improvement remains to be demonstrated.

## References

[1] Hacking and Countermeasure Research Lab, “Car-Hacking Dataset.” https://ocslab.hksecurity.net/Datasets/car-hacking-dataset

[2] M. E. Verma et al., “A comprehensive guide to CAN IDS data and introduction of the ROAD dataset,” PLOS ONE, vol. 19, no. 1, e0296879, 2024. doi:10.1371/journal.pone.0296879

[3] M. H. Shahriar, Y. Xiao, P. Moriano, W. Lou, and Y. T. Hou, “CANShield: Deep learning-based intrusion detection framework for controller area networks at the signal-level,” IEEE Internet of Things Journal. doi:10.1109/JIOT.2023.3303271

[4] S. Jeong, S. Lee, H. Lee, and H. K. Kim, “X-CANIDS: Signal-aware explainable intrusion detection system for controller area network-based in-vehicle network,” IEEE Transactions on Vehicular Technology, vol. 73, no. 3, pp. 3230-3246, 2024. doi:10.1109/TVT.2023.3327275

[5] F. Wei, H. Li, Z. Zhao, and H. Hu, “xNIDS: Explaining deep learning-based network intrusion detection systems for active intrusion responses,” in Proc. USENIX Security, pp. 4337-4354, 2023. https://www.usenix.org/conference/usenixsecurity23/presentation/wei-feng

[6] D. H. Blevins et al., “Time-Based CAN Intrusion Detection Benchmark,” in Proc. Workshop on Automotive and Autonomous Vehicle Security (AutoSec), 2021. doi:10.14722/autosec.2021.23013

[7] Y. Chevalier, “Data Exchange for Anomaly Detection: Analysis of CAN bus logs,” in Proc. Conference on Artificial Intelligence for Defense (CAID), pp. 1-8, 2021. https://caid-conference.eu/wp-content/uploads/2023/03/CAID_2021_actes_de_conference.pdf

[8] C. Hegde, M. R. Reddy, and K. Sheelavant, “Behavioral Residualization for Unsupervised Intrusion Detection in Automotive CAN Networks,” arXiv:2608.05548v2, preprint, Nov. 3, 2026. https://arxiv.org/abs/2608.05548v2

## Appendix A. Supporting Metrics and Evidence

The attached RUN_METRICS.csv contains all 30 per-seed records, including precision, recall, F1, average precision, alarm counts, delays, parameter counts, and forward latency. FAMILY_METRICS.csv and ROAD_SUBGROUP_METRICS.csv preserve the family and subgroup outcomes. Exact run source and protocol hashes are retained in the run table. Figure S2 compares precision and recall over the saved scores. Its curves describe the ranking over cutoffs; the operating points used in the main results remain frozen. The horizontal gray line marks the positive-window prevalence in each dataset.

[[FUZZING]]

The PDF attachments include the experiment table's evidence index and the focal results used to check the coolant and reverse-light claims. The audit notes later in this appendix describe what each replay verified.

<!-- page -->

## Appendix A.1. Additional Proposal Measurements

Tables S1 to S4 retain historical definitions. Detected episodes are listed by seed, followed by the total in each run. Other entries show means and sample standard deviations over the three seeds. Clean rates use elapsed capture time. Exact values are in the attached run table.

[[EPISODES_CH]]

[[EPISODES_ROAD]]

[[LATENCY_CH]]

[[LATENCY_ROAD]]

For the ROAD event supplement, original and derived captures were also evaluated separately using published attack intervals and the valid-window continuity rule. Combined detected 16/16 original and 13/13 derived events in every seed under that convention. Those 29 events do not represent 29 independent acquisitions. ROAD_EVENT_METRICS.csv stores the per-capture event status and hit-only delay, including misses and unscorable cases.

<!-- page -->

## Appendix A.2. Focal Methods and Artifact Access

### Target fields and fitting population

The coolant comparison uses anonymized CAN ID 1255 (decimal), byte index 5, with zero-based bytes. It requires DLC at least 6. The reverse-light comparison uses ID 208 (decimal), bit 19 in LSB0 indexing, where bit 0 is the least significant bit of byte 0. These are transmitted fields in ROAD's anonymized vehicle mapping, not independently authenticated physical measurements.

The focal fitting set retains up to 256 evenly spaced source positions for each ID within each of the seven original fitting captures. Both target IDs contribute 256 rows per capture. The 1,792 selected rows differ from a histogram of all available target traffic. All intervening frames remain available when reconstructing causal context; subsampling selects fitting targets, not the prior traffic visible to the predictor.

### Frozen contextual predictor

The contextual reverse-light model originates in Experiment 007. It is L2-regularized logistic regression fitted to 1,792 selected rows, with 1,461 OFF and 331 ON labels, separate from the GRU benchmark. The input has 7,035 coordinates: 64 payload bits and three metadata values for each of 105 other known IDs. The most recent prior frame is usable if no more than one second old and its DLC is positive. Metadata comprises availability, DLC/8, and log(1 + age)/log(2). Ineligible blocks and bits beyond DLC are masked. If no eligible other-ID history exists, the predictor returns the fitted marginal probability. Current-frame inputs and target-ID history are excluded.

Fitting uses C = 1, the newton-cg solver, an unpenalized intercept, tolerance 0.000001, at most 300 iterations, no class weighting, and seed 42. The fitted marginal prior is retained from the same fitting population. Thus prior subtraction in 020 refers to the fitted reference, not the frequency of ON traffic in the test recordings. Unresolved positives count as misses and unresolved clean observations count toward the clean budget.

### Source-linked paired comparisons

Each labeled injected target is linked to the nearest preceding same-ID source frame. That comparator must have label zero, equal DLC, a complete target field, and no transmitted differences outside the target mask. A predecessor cannot be reused. The rule does not search farther back after a failed match and imposes no upper pair-delay cutoff. Label zero identifies a legitimate-source comparator; it does not establish the true physical vehicle state.

The comparison substitutes the two observed target values into each fixed context, holding other inputs unchanged. All 13,551 focal targets across seven original captures had eligible partners. Reverse-light results distinguish the comparator's context from the injected frame's context. Comparing each transmission at its own context is a separate descriptive measure. Paired preferences establish a score ordering for this value contrast, not authentication of a physical parent or the alarm rate on unrelated clean traffic.

### Artifact availability

The accompanying CAN_REPORT_SUPPLEMENT.zip contains the PDF's ten evidence attachments, split and preprocessing details, focal model specifications, selected source files, and exact component checkpoints with a SHA-256 manifest. Use its README to inspect saved results or check the small coolant component. These materials support result auditing and component inspection; they are not a turnkey reproduction of every training run. Raw recordings and full historical scores are not bundled.

See https://github.com/pjmitchell7/cav-security-lab/tree/5befbb4a836a96ef118fc21e31b0663989f3c06e for source at revision 5befbb4a836a96ef118fc21e31b0663989f3c06e. It is private and requires permission. That revision includes the coolant component, not the complete later reporting package. The separate supplement supplies the files needed for the checks described here. In the PDF, evidence files are available through a reader's Attachments panel; browser viewers may not expose them. Distributed run and family CSVs omit machine-local path columns while retaining the numerical rows and source hashes. Matrix paths identify original workspace evidence and are not public download links.

<!-- page -->

## Appendix A.3. Population Crosswalk and Focal Checks

[[POPULATION_CROSSWALK]]

[[FOCAL_CALIBRATION]]

[[FOCAL_RANKS]]

For N resolved calibration scores sorted ascending, the cutoff is the zero-indexed score at ceil(0.99(N - 1)). Only strictly higher scores trigger. The 022 ranks are one-indexed within labeled attack groups sorted from largest to smallest. Their scores are diagnostic bounds rather than newly calibrated cutoffs.

The 43 coolant target frames came from a single original capture. The 33 sustained frames are nested and share that capture. Focal analysis uses recorded frame labels and the transmitted target fields in the original captures. The preceding methods describe their routing and the source-linked comparisons.

### Audit coverage

The PDF attachments include the 019 calibration and target summary, the 020 scientific replay results, and the exact 022 attack-rank and clean-count records. The 019 separate replay checked fitting membership, calibration, and target and clean counts. The 020 separate raw replay checked calibration, all nine evaluation captures, and the matched pairs. The 022 clean replay reproduced the frozen counts and counted the lower bound on the same observed populations. These are within-project checks. Independent laboratory replication and reserved-capture confirmation remain open.

## Appendix B. Engineering Experiment Matrix

The following pages record the question, evaluation scope, verified result or stopping reason, and decision for the proposal, precursor comparisons, and experiments 001 through 022. The attached experiment TSV provides an evidence path for each row.
