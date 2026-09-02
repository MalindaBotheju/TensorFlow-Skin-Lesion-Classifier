# AWS setup — DynamoDB prediction logging

This adds simple prediction logging to the app so you can review past predictions
later (e.g. for a research write-up). No S3, no RDS — just one DynamoDB table.

## 1. Create the DynamoDB table

1. Go to the AWS Console → search "DynamoDB" → **Create table**.
2. Table name: `skin_lesion_predictions`
3. Partition key: `prediction_id` (type: String)
4. Leave everything else on defaults ("On-demand" capacity mode is fine — this is
   what keeps it free at low volume).
5. Click **Create table**.

## 2. Create an IAM user with limited access (don't use your root account)

1. Go to **IAM** → **Users** → **Create user**.
2. Name it something like `skin-lesion-app`.
3. Attach a policy — easiest is to attach the AWS-managed `AmazonDynamoDBFullAccess`
   policy for now (fine for a personal portfolio project; for anything more serious
   you'd scope this down to just your one table).
4. After creating the user, go to **Security credentials** → **Create access key**
   → choose "Application running outside AWS" → create it.
5. Copy the **Access key ID** and **Secret access key** — you'll only see the
   secret once.

## 3. Set credentials locally

In your `app/` folder, create a file called `.env` (don't commit this to GitHub):

```
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1
DYNAMODB_TABLE=skin_lesion_predictions
```

Make sure `.env` is in your `.gitignore` (see the updated `.gitignore` in this
folder) — never commit AWS credentials to a public repo.

## 4. If deploying to Streamlit Community Cloud later

Instead of a `.env` file, you'd add these same four values under
**App settings → Secrets** in the Streamlit Cloud dashboard, in TOML format:

```toml
AWS_ACCESS_KEY_ID = "your_access_key_here"
AWS_SECRET_ACCESS_KEY = "your_secret_key_here"
AWS_REGION = "us-east-1"
DYNAMODB_TABLE = "skin_lesion_predictions"
```

## What gets logged

Each prediction writes one small record:
- `prediction_id` (unique ID)
- `timestamp`
- `predicted_class` and `confidence`
- `top3` (top three classes with confidence, as a string)

No uploaded images are stored — just the prediction result. This keeps storage
trivial and avoids the privacy/cost overhead of storing images in S3.
