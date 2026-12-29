# evalkit

evalkit is a small Python framework for anyone who changes a prompt, a model or a tool in an LLM system and wants
to know whether the results got better or worse. It runs the system on a fixed set of cases, grades each output,
and compares the results with the last run.

It is a personal project at version 0.1.0, so expect the API to change.

## What you get

`examples/recipes.py` tests a small program that finds the item in a line of a recipe. These two commands test two
versions of it. They need a [clone](docs/guide.md#install) of this repository, and no API key:

```
RECIPES_OFFLINE=1 evalkit run examples/recipes.py
RECIPES_OFFLINE=1 RECIPES_STUB=v2 evalkit run examples/recipes.py
```

evalkit compares the second run with the first. This is its report, cut to the lines that matter:

> **Mixed.** 1 case(s) improved and 1 regressed. Review the regressions before shipping.
>
> | scorer | baseline | candidate | Δ pts | regressed | improved |
> |---|---:|---:|---:|---:|---:|
> | item | 87.5% | 87.5% | 0.0 | 1 | 1 |

The pass rate did not move, but version 2 fixed one case and broke another. The
[full report](examples/example-comparison-report.md) shows both cases, with the old and the new output.

## Install

```
pip install 'evalkit @ git+https://github.com/malston/evalkit'
```

It comes from GitHub because the `evalkit` on PyPI is another project. It needs Python 3.10 or newer, and no other
package. For the LLM judge, the examples or development, see [Install](docs/guide.md#install) in the guide.

## Learn more

- [Why evalkit](docs/why-evalkit.md): start here if evals are new to you.
- [When to use another tool](docs/why-evalkit.md#when-to-use-another-tool): what evalkit is good for, and where to look
  for the rest.
- [How evalkit works](docs/how-it-works.html): an interactive page that shows what a run does and lets you try the rules.
  GitHub shows only its source code, so download the file, or open it from a clone.
- [Guide](docs/guide.md): how to use evalkit, from the first run to the reference for each part.
- [Principles for evals of agent skills](docs/evals-for-agent-skills-principles.md): what to compare a skill with, how
  to keep a trial clean, and how many cases to run, with sources.
- [Spec](SPEC.md): exactly what each part does, and what is planned next.
- [Exercises](exercises/README.md): three hands-on exercises.

## Problems and contributions

Report a problem in [GitHub Issues](https://github.com/malston/evalkit/issues). Contributions are welcome;
please open an issue before you send a pull request.

## License

MIT. See [LICENSE](LICENSE).
