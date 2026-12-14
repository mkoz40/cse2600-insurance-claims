# Medical insurance data

[medical_insurance.csv](medical_insurance.csv) contains 100,000 records and 54 columns. The supplied file matches version 1 of Mohan Krishna Thalla’s [Medical Insurance Cost Prediction](https://www.kaggle.com/datasets/mohankrishnathalla/medical-insurance-cost-prediction) on Kaggle byte for byte. Kaggle lists the dataset under CC0.

The project brief describes synthetic records. Slide 12 describes them as real. The public dataset description reviewed during validation does not resolve that difference. The checksum verifies the file, not how its records were created.

## Fields used by the scripts

| Role | Columns |
| --- | --- |
| Target in dollars | `total_claims_paid` |
| Numeric predictors | `annual_premium`, `visits_last_year`, `age`, `chronic_count`, `hospitalizations_last_3yrs`, `risk_score` |
| Categorical predictors | `network_tier`, `smoker`, `plan_type` |
| Exploratory plot outcome | `annual_medical_cost` |

Neither model uses `person_id`, `claims_count`, or `avg_claim_amount` as predictors. Both scripts expect this CSV in the same directory as this README.

## SHA-256

```text
94cbbfaf9468a668a0cd5395a6a2bda9e9041551fedc54b82f326808a746752a
```
