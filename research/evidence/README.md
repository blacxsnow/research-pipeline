# Evidence Graph

Tracks claims with supporting and conflicting evidence. Links papers, experiments, and hypotheses into a structured knowledge graph.

## Structure

| Directory | Purpose |
|-----------|---------|
| [claims/](claims/) | Individual claims, each documented with evidence links |
| [supporting/](supporting/) | Evidence that supports specific claims |
| [conflicting/](conflicting/) | Evidence that contradicts specific claims |

## Claim Template

```markdown
# CLAIM-{NNN}: {Claim Statement}

## Status
{Supported / Conflicting Evidence / Unresolved / Rejected}

## Supporting Evidence
- PAPER-{ID}: {Key finding}
- EXP-{ID}: {Experimental result}

## Conflicting Evidence
- PAPER-{ID}: {Key finding}
- EXP-{ID}: {Experimental result}

## Related Hypotheses
- HYP-{ID}

## Last Updated
{YYYY-MM-DD}
```
