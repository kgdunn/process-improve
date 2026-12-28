- **`process_improve.__version__`.** It gives the installed release, so that a report or a notebook can say which one
  computed its numbers. It is read when it is first asked for, so `import process_improve` takes no longer. The MCP
  server names the same version in its answer to `initialize`, where the field was empty (#1977).
