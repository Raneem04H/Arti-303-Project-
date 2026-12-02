# AI Usage Report — Member 6

**Tool used:** ChatGPT  
**Scope:** Streamlit interface for customer support ticket classification.

## Requests and assistance

- Asked for step-by-step guidance on developing the Member 6 interface.
  ChatGPT suggested how to connect the app to the team's saved Logistic
  Regression model and reuse the existing prediction function.
- Asked for help adding CSV upload, input validation, and the team's
  EDA charts. ChatGPT drafted code and suggested test cases.
- Asked for help documenting how to run the app. ChatGPT drafted the
  Streamlit setup and launch instructions for the README.

## Verification

I ran the app locally in WSL and verified that it classified a single
ticket and a two-row CSV, warned when both ticket fields were empty,
reported a missing CSV column, and displayed a different chart when I
changed the selection. I captured screenshots of the results.