# Claude Skills

Skills that let someone use the `process-improve` tooling from their own
Claude account, without a server, an account on anyone's website, or an API
key held by a third party.

The library is the computation; the skill carries the methodology. That split
is deliberate: a language model asked to *do* design of experiments will
happily write out a design matrix that looks right and is not (see
`doe-designer/references/verification.md` for the evidence). The skill's job
is to route the model to a catalog-backed generator and a verifier instead.

## Available skills

| Skill | What it does |
|---|---|
| [`doe-designer`](doe-designer/) | Plan, generate, verify and analyze designed experiments |
| [`doe-reviewer`](doe-reviewer/) | Review a document about a designed experiment: check the design and the analysis, reproduce the reported numbers, and return a structured report with the Python code that reproduces it |

The reviewer's code and its instructions are in the library itself
(`process_improve.review`), so they are the same version as the tools they call.
The `doe-reviewer` skill only tells Claude where to find them, and any other
assistant that can run a command can use them without the skill:

```bash
pip install process-improve
python -m process_improve.review instructions   # how to make a review, for the assistant to read
```

Then ask the assistant to run that command and to follow what it prints for your
document. This route is tested with Claude Code; other assistants are not tested.

## Installing

### Claude Code, as a plugin

```
/plugin marketplace add kgdunn/process-improve
/plugin install doe-designer@process-improve
```

### Claude Code or Claude Desktop, as a local skill

Copy the skill folder into either location:

```bash
# Available in every project
cp -r skills/doe-designer ~/.claude/skills/

# Available in one project only
cp -r skills/doe-designer .claude/skills/
```

### claude.ai

Zip the skill folder and upload it under Settings, Capabilities, Skills.

```bash
cd skills && zip -r doe-designer.zip doe-designer
```

Note that the claude.ai code sandbox has restricted network access, so
`process-improve` may not be installable at runtime there. The Claude Code and
Claude Desktop routes are the reliable ones.

## The MCP alternative

If you want the tools without the methodology, `process-improve` also ships an
MCP server exposing the same registry:

```bash
pip install 'process-improve[mcp]'
```

```json
{
  "mcpServers": {
    "process-improve": {
      "command": "process-improve-mcp"
    }
  }
}
```

The two compose well. The MCP server gives Claude the tools; the skill tells
it when and why to reach for each one, and what to do with the answer. Running
both is the best of it.

An assistant that runs somewhere else, such as Microsoft Copilot Studio, reaches
the same server over HTTP: `process-improve-mcp --transport streamable-http`.
The steps for each assistant are in
[Use the tools from an AI assistant](https://github.com/kgdunn/process-improve/blob/main/docs/user_guide/ai_assistants.rst).

## Requirements

```bash
pip install 'process-improve[plotting]'
```

Each script also carries a PEP 723 header, so `uv run --script <script>` will
resolve its own dependencies with nothing installed in advance.

## License

MIT, the same as the rest of the repository. The skill text and code are
covered; the output is not engineering or statistical validation. Review any
design before spending lab time on it, which is exactly what the verification
step in `doe-designer` is for.
