# Contributing to SLTK

## Development Setup

```bash
git clone https://github.com/ed-fish/Sign-Language-Toolkit.git
cd Sign-Language-Toolkit
pip install -e ".[dev]"
```

## Running Tests

```bash
pip install -e ".[test]"
pytest                         # default tier, same as CI (skips count as failures)
pytest -m integration          # real datasets/weights; set SLTK_TEST_*_ROOT first
pip install -e ".[test-gpu]"   # on a CUDA machine
pytest -m gpu                  # torch/CUDA tests; include the result in PRs touching them
```

See [docs/testing.md](docs/testing.md) for the test tiers and the rules every test follows.

## Code Style

We use **black** for formatting, **ruff** for linting, and **mypy** for type checking:

```bash
black sltk/
ruff check sltk/
mypy sltk/
```

### Vendored / External Code

The following directories contain vendored third-party code and are excluded from linting:

- `sltk/extraction/wilor_deps/`
- `sltk/extraction/smplfx_deps/`
- `sltk/extraction/depth_anything_deps/`
- `sltk/extraction/nlf_deps/`
- `sltk/extraction/rtmpose_deps/`
- `sltk/extraction/teaser_deps/`
- `sltk/embedding/signrep_models/backbones/`

Do not modify these unless updating the upstream dependency.

### Docstring standard

Public API uses **Google-style docstrings** with `Args:` / `Returns:` / `Raises:`
sections. `mkdocstrings` renders these into the API reference.

## Extending SLTK

To add a new extractor backend, dataset loader, metric, pose format, NMS
detector, or annotation converter, see the
**[Extending SLTK guide](docs/extending.md)**. Each extension point has a
concrete recipe listing the exact files to touch, the base class / registry /
decorator to use, and the canonical existing example to copy from. For the
subsystem map, dependency direction, and data contracts, see
[`ARCHITECTURE.md`](ARCHITECTURE.md).

## Building Documentation

```bash
pip install -e ".[docs]"
mkdocs serve              # local preview at http://127.0.0.1:8000
mkdocs build              # build static site to site/
```

## Licence and Sign-off (DCO)

SLTK is released under the [PolyForm Noncommercial License 1.0.0](LICENSE): free to use, modify and share for non-commercial purposes. Contributions are accepted under the same licence.

Every commit must carry a `Signed-off-by` line certifying the [Developer Certificate of Origin](DCO): that you wrote the change, or otherwise have the right to submit it under this project's licence. Add it with the `-s` flag:

```bash
git commit -s -m "fix(extraction): handle empty frames"
# → Signed-off-by: Your Name <you@example.com>
```

Use your real name and an email address you control. To sign off commits you have already made on a branch, run `git rebase --signoff main` and force-push the branch.

Code you copy from another project must have a licence that allows it to be included here. Say where it came from in the PR, and keep its notice.

## Pull Request Process

1. Create a feature branch from `main`
2. Make your changes with tests where applicable
3. Run `black`, `ruff`, and `mypy` before committing
4. Sign off every commit (`git commit -s`)
5. Open a PR with a clear description of what changed and why
