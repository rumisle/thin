# Releasing

thin is on PyPI as a wheel for Linux x86_64, for CPython 3.10 and later, and an sdist. Its version is `version` in
`Cargo.toml`, and nowhere else. Before 1.0 a release that breaks something raises the second number, any other the third.

1. Set the version, let `cargo check` update `Cargo.lock`, and put it over the notes in `CHANGELOG.md`.
2. Push to `main` and wait for CI.
3. `git tag v<version> && git push origin v<version>`. `.github/workflows/release.yml` compares the tag with
   `Cargo.toml`, builds, runs the tests on the installed wheel, and uploads once someone approves.

Run by hand (Actions, release, Run workflow) it does the same to TestPyPI. Both take each version once.

It needs, once: on PyPI and TestPyPI a trusted publisher (owner `rumisle`, repository `thin`, workflow `release.yml`,
environment `pypi` or `testpypi`), and on GitHub those two environments, `pypi` with a required reviewer.
