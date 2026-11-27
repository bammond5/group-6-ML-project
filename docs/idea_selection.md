# Idea Selection

## Ideation
Between us we came up with the following ideas:

### Robbery Offence Type
The Toronto police have a database that documents all of the robberies that have occurred. This includes what type of offence was committed (mugging, purse snatch, etc.), which we would be using as the label for supervised learning to take it on as a classification problem. 

Data format: CSV
Data size: 28 features, 41,542 records
Data source: https://data.tps.ca/datasets/d0e1e98de5f945faa2fe635dee3f4062/explore?location=21.921265%2C-39.817614%2C2&showTable=true

### Student Loans Forgiveness
This is a classification problem to answer the following questions:
    - Is a student likely to request a loan remission or loan forgiveness on their student loans in the first six months after they graduated from their program?
    - Is the student likely to seek government assistance in repaying their government-sponsored student loans? (i.e. Repayment assistance plan (RAP))?

Data format: CSV
Data size: 114 features, 16,138 records
Data source: Statistics Canada; national surveys; https://www150.statcan.gc.ca/n1/en/type/surveys?MM=1
https://www150.statcan.gc.ca/n1/pub/81m0011x/81m0011x2019001-eng.htm


### Size of Student Debt
This is a regression problem: predicting debt size from government-student loan program

Data format: CSV
Data size: 114 features, 16,138 records
Data source: Statistics Canada; national surveys; https://www150.statcan.gc.ca/n1/en/type/surveys?MM=1
https://www150.statcan.gc.ca/n1/pub/81m0011x/81m0011x2019001-eng.htm

## Decision

We decided to go for the Student Loan Forgiveness model as we thought it was likely that the Robbery Offence Type would be unlikely to provide predictions with any significant degree of accuracy, but by building a classification model on the student loan data we would be able to pivot back to using that dataset more easily if results did not go our way with the project we are building.