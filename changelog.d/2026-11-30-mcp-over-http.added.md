- **The MCP server can be reached from another machine.** `process-improve-mcp --transport streamable-http`
  serves the registered tools over Streamable HTTP at `/mcp`, which is what Microsoft Copilot Studio and
  Microsoft 365 Copilot take; stdio stays the default. Over HTTP every call runs in safe mode (validated, in a
  process of its own, with a time and a memory limit), and on any address but a loopback one a caller must
  present the key in `PROCESS_IMPROVE_MCP_API_KEY`, in an `X-API-Key` header or as a bearer token; the server
  does not start there without one. A new page of the user guide, "Use the tools from an AI assistant", has the
  steps for GitHub Copilot in VS Code, Copilot Studio and Claude.
