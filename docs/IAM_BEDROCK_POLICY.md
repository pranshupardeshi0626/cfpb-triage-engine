# Minimal IAM Policy for AWS Bedrock Inference

Attach this least-privilege policy to the IAM user or task role running the analytics agent. Replace `<REGION>`, `<ACCOUNT_ID>`, and `<MODEL_OR_INFERENCE_PROFILE_ARN>` with your specific Bedrock target ARN.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "AllowInvokeSpecificBedrockModelOnly",
      "Effect": "Allow",
      "Action": "bedrock:InvokeModel",
      "Resource": "arn:aws:bedrock:<REGION>:<ACCOUNT_ID>:inference-profile/<MODEL_OR_INFERENCE_PROFILE_ID>"
    }
  ]
}
```

- If calling a foundation model directly instead of a cross-region inference profile, scope `Resource` to:
  `arn:aws:bedrock:<REGION>::foundation-model/<MODEL_ID>`
- Never hardcode AWS keys inside `.env.example`, `Dockerfile`, or Git commits; pass credentials via environment variables (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, or an IAM role) at runtime.
- Set `LLM_BACKEND=off` whenever you only need prepared DuckDB SQL queries and deterministic TF-IDF classification.
