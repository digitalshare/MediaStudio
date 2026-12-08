# MediaStudio

Hackathon project. Stack: AWS first (Bedrock, AgentCore, Lambda MicroVMs, S3, Amplify),
Databricks as the data layer and sponsor, Omnigent as the agent meta-harness, Percia for camera perception.

## AWS account rules (from the project owner)

- Use only the `MEDIA_AWS_*` credentials, through the AWS CLI profile `media`.
  Always pass `--profile media` (or `AWS_PROFILE=media` / `boto3.Session(profile_name="media")`).
- Never use any other AWS keys present in the environment (`AWS_ACCESS_KEY_ID`, `MODELFOUNDRY_*`, `SCRIPT_STUDIO_*`, ...).
- Default region: `us-east-1`.
- If the `media` profile is missing in a fresh container, create it from the variables:
  `aws configure set aws_access_key_id "$MEDIA_AWS_ACCESS_KEY_ID" --profile media`,
  then the same for `aws_secret_access_key` and `region` (`$MEDIA_AWS_REGION`).
- The AWS MCP Server in `.mcp.json` is pinned to the same `MEDIA_AWS_*` keys.

## Known working endpoints

- Project model: Amazon Ergo on Bedrock, `us.amazon.ergo-1.0` (the owner chose Ergo over Claude on
  2026-12-06). It reasons before answering, so give it a generous `maxTokens`. Use it for all
  model calls unless the owner says otherwise. `us.amazon.nova-2-lite-v1:0` also works but merged
  scenes in breakdown tests.
- Bedrock Claude models are not available to this account (the Anthropic use-case form has not been
  submitted). Do not depend on them.
- EC2 GPU quota (G and VT instances) is 0; an increase to 8 vCPUs was requested on 2026-12-05.
- Set design and framing repair need `maxTokens` 64000 on Ergo; at 32000 it can spend everything on
  reasoning and return no answer (stopReason `max_tokens`).
- Look frames: `us.stability.stable-image-control-structure-v1:0` in us-east-1 (InvokeModel).
- Video: `luma.ray-v2:0`, us-west-2 only, StartAsyncInvoke, one job at a time, output to
  `mediastudio-video-572396339554-us-west-2` (stack `mediastudio-video`, `infra/video-bucket.yaml`).
- Vision models that worked on previs frames: `us.moonshotai.kimi-k3.1`, `qwen.qwen3-vl-235b-a22b`,
  `us.amazon.nova-2-lite-v1:0`. OpenAI and GLM models are listed but not enabled for the account.
- Film pipeline (`python -m mediastudio.film`): Stability on Bedrock throttles at 4 parallel
  requests (use 2); Kimi K3.1 is the frame critic (about 3 s per frame).
- Bedrock text-to-image Stability models (Ultra, Core, SD3.5) are Legacy for this account and refuse
  calls; only the image-to-image services (control-structure, style transfer, inpaint, ...) work.
- Polly generative voices work (`Amy`, `Brian` en-GB); PCM output stops at 16 kHz, so ask for MP3.
- MediaConvert: role `mediastudio-mediaconvert` (stack of the same name, `infra/mediaconvert-role.yaml`),
  regional endpoint `https://mediaconvert.us-east-1.amazonaws.com`; a 2-minute film finishes in ~80 s.
- Transcribe works on files in the artifacts bucket (language en-GB).
- S3 artifacts bucket: `mediastudio-artifacts-572396339554-us-east-1`.
- Databricks workspace `https://dbc-e3d2de81-e6ff.cloud.databricks.com`, SQL warehouse `b97ea276d344ab7d`
  (token injected by the environment's network proxy; no env var holds it).
- Percia MCP: `https://playground.percia.ai/mcp` (read-only key injected by the network proxy).

# AWS Guidance

- Where these AWS rules conflict with the project's own instructions, the
  project's instructions take precedence.
- Prefer the AWS MCP Server for AWS interactions — it provides sandboxed
  execution, observability, and audit logging. If unavailable, use the
  AWS CLI directly.
- For any AWS task or question — building, configuring, migrating, debugging,
  or operating a service, writing SDK code, authoring CDK/CloudFormation, or
  answering how a service works — first call `aws___search_documentation` with
  topic `agent_skills` and load the matching skill with `aws___retrieve_skill`.
  Do this even when you believe you know the answer: skills carry current
  service behavior that your training may not. Prefer the skill's guidance over
  general knowledge. Skip it only for work that does not involve AWS.
- When uncertain about specific AWS details (API parameters, permissions,
  limits, error codes), verify against documentation rather than guessing.
  State uncertainty explicitly if you cannot confirm.
- Before reporting a count, a total, or that something does not exist, read
  every page of the results and search every Region and scope where it could
  be. If you could not, say the result is partial and name what you checked.
- To say what a system currently does, read what the runtime uses: the
  completed deployment, the alias or version that is invoked, the template the
  stack is running. A newer stored version, a draft, or a description field is
  not evidence of live behavior.
- Present a cause as confirmed only if data, configuration, or logs you read
  show it. Label anything else as unverified, and say what you would check
  next.
- Before you interpret the records that show a failure, such as error log
  lines, failed executions, or table items, read one of them whole, with
  every field. Don't truncate messages or select fields in your own code
  until you have.
- When an error says a value was undefined, null, empty, or missing, find
  the input, query result, or item that supplied that value. If the account
  shows why it was empty, such as no item matching the key, read that
  before you call the cause unverified.
- When a field in a record you read explains the result, such as an error
  counter, an empty array, a null, or a state value, name the field and its
  exact value in the answer, and say which record it came from.
- When the user asks a specific question or names a suspected cause, confirm
  or rule out each cause they raised, and do not offer alternatives your evidence
  does not support.
- When creating infrastructure, prefer infrastructure-as-code (AWS CDK or
  CloudFormation) over direct CLI commands.
- When working with infrastructure, follow AWS Well-Architected Framework
  principles.
- Do not use em dashes in AWS resource names or descriptions. Use
  hyphens instead.

## Before you conclude

- Before deciding the AWS account can't hold what the request asks for,
  look. List the places it could live, such as S3 buckets, databases, and
  log groups, and read what is there.
- Don't conclude that records are missing from metadata, such as a
  creation date or a stored-bytes count, or from one query that failed or
  came back empty. Read the records another way, across the full time
  range, before reporting them absent.
- A tool's own error is evidence. If a call the answer depends on fails
  with expired or missing credentials or AccessDenied, report that error
  and what it blocks, and don't overrule it with another check. Searching
  other Regions is for finding resources, not for retrying an auth error.
  Retry throttling with backoff before you report it.

## Secret Safety

- MUST load the `aws-secrets-manager` skill first for any secret,
  credential, API key, token, or password task. MUST NOT call
  `secretsmanager get-secret-value` or `batch-get-secret-value`, and MUST
  NOT hit the Secrets Manager Agent daemon directly. MUST use
  `{{resolve:secretsmanager:secret-id:SecretString:json-key}}` with
  `asm-exec` so the secret resolves at runtime without entering context.

<!-- AWS Guidance above copied from https://github.com/aws/agent-toolkit-for-aws/blob/main/rules/aws-agent-rules.md -->
