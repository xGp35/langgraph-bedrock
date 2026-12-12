# langgraph-bedrock

Experimenting with LangGraph and Claude on AWS Bedrock. Bedrock is only reachable from the
LZ DA EC2 instance (`ssh ec2-incorta`), so code runs there.

## Workflow

Edit locally, sync to EC2, run there:

```bash
./sync.sh                      # rsync to ec2-incorta:~/Projects/langgraph-bedrock + uv sync
ssh ec2-incorta 'cd ~/Projects/langgraph-bedrock && ~/.local/bin/uv run langgraph-bedrock'
```

Env overrides: `BEDROCK_MODEL_ID` (default `us.anthropic.claude-sonnet-5`), `AWS_REGION` (default `us-east-1`).

Model access (account `incorta_role`, us-east-1): `us.anthropic.claude-sonnet-5` and
`us.anthropic.claude-haiku-4-5-20251001-v1:0` work. The 5.5 models are listed but not
subscribed (Marketplace AccessDenied).
