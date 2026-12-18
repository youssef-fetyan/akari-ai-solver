# AI Usage in Akari AI Solver

This project uses AI coding assistants as part of a structured, spec-driven development workflow.

## Workflow & Skills ([Matt Pocock Skills / MattSkills](https://github.com/mattpocock/skills))

We use **MattSkills** to keep AI-assisted design, planning, and implementation consistent and well-tested. In particular, our workflow relies on four core skills:

- **`grill-with-docs`**: Runs a focused design interview to stress-test plans and resolve edge cases before coding, while capturing domain decisions in documentation (ADRs and glossary) along the way.
- **`to-spec`**: Synthesizes the discussion and codebase context into a clear specification—covering the problem statement, solution, user stories, implementation decisions, and testing boundaries—and publishes it to the issue tracker.
- **`to-tickets`**: Breaks a spec or plan into small, vertical tracer-bullet tickets with explicit blocking dependencies and publishes them to the issue tracker.
- **`implement-spec`**: Executes a spec's task graph of tickets on an integration branch using parallel TDD implementer subagents, followed by an automated code review pass before merging.

## Models Used

- **Neon**
- **Opus 5.5**
