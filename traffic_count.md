# Traffic Count and Travel Time Documentation

## Traffic Count

Traffic count data is a basic component in the development, calibration, and validation of traffic simulation models in PTV VISSIM. It provides essential information on vehicle volumes, turning movements, which form the fundamental for replicating real-world traffic conditions within the model. Incorporating traffic count data into VISSIM is essential toward achieving reliable calibration. In practice, this is done through vehicle input objects, where time-dependent traffic flows are assigned to the appropriate entry links. When movement data is available, vehicles can be directed along different paths using static route assignments or through dynamic procedures such as VISSIM's Dynamic Traffic Assignment (DTA) module.

Beyond demand specification, traffic count data also serves a critical role in model calibration. The goal of calibration is to reduce the gap between simulated and observed traffic volumes at critical locations. This process generally requires adjustments to input flows, route choice proportions, and driver behavior parameters, including car-following, lane-changing, and desired speed distributions. The effectiveness of calibration is usually evaluated through statistical measures of fitness, with the GEH statistic being one of the most widely used indicators.

$$GEH = \sqrt{\frac{2(S - C)^{2}}{S + C}}$$

Where:
- **S** is the initial volume
- **C** is the observed volume

A GEH value below 5.0 is generally considered acceptable for hourly traffic volumes.

After running the simulation, VISSIM's evaluation tools allow the extraction of initial traffic volumes on links and at turn movements. These outputs are compared directly against field counts to assess model validity. If discrepancies persist, further model refinement is undertaken to ensure that the simulation accurately reflects real-world traffic conditions.

In summary, traffic count data serves not only as the basis for modeling vehicle flows in VISSIM but also as a key reference for ensuring that the simulation model replicates observed behaviors with a high degree of fidelity. Accurate application of traffic count data strengthens the credibility of simulation results, supporting more reliable analysis, design, and operational decision-making.

## Travel Time

Travel time is a fundamental measure used to validate roundabout simulation models because it reflects the actual delays experienced by drivers, serving as a key indicator of operational performance. Unlike speed or traffic volume, travel time captures the combined effects of several factors, including delays, conflicts within the circulating flow, geometric design, and driver's behavior. Thus, it is widely regarded as a dependable factor for assessing whether a simulation can accurately replicate real-world traffic conditions.

In addition, travel time is closely tied to the concept of Level of Service (LOS), which transportation agencies use to classify traffic performance. Shorter travel times generally indicate a higher LOS, while longer travel times point to congestion and reduced efficiency. Ensuring that simulated travel times align with field data is therefore critical not only for validation but also for providing reliable support in planning, design, and policy decisions.

In this study, a paired-sample t-test was applied to examine whether the mean difference between observed and simulated travel times is statistically significant. The null hypothesis (H₀) assumes no significant difference between the two sets of data, whereas the alternative hypothesis (H₁) assumes that such a difference does exist. When the p-value exceeds the selected significance level (e.g., 0.05), the simulation results are considered statistically consistent with observed conditions, indicating that the model is valid. Conversely, if a significant difference is detected, adjustments to driver behavior parameters or geometric design settings within the simulation may be necessary.