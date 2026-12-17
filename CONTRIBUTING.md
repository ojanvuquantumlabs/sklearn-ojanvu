# Collaborator & Release Guide (`sklearn-ojanvu`)

Welcome to **`sklearn-ojanvu`**! Follow this guide for local development, testing, version bumping, and automated PyPI releases.

---

## 1. Local Development Setup

```bash
git clone https://github.com/ojanvuquantumlabs/sklearn-ojanvu.git
cd sklearn-ojanvu
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## 2. Running Tests

- **Offline CI Unit Tests (no API key needed):**
  ```bash
  pytest -v
  ```
- **Full Live Planck 2 Hardware Tests:**
  ```bash
  export OJANVU_API_KEY="oj_live_..."
  pytest -v
  ```

> **Important Rule:** Never commit API keys, `.env` files, or mock/local fallback solvers into production code. All real user executions must run on live Ojanvu Planck 2 hardware (`https://api.ojanvu.com`).

---

## 3. How to Bump Version & Publish Automatically to PyPI

PyPI publishing is **100% automated** via GitHub Actions ([`.github/workflows/publish.yml`](.github/workflows/publish.yml)) using **PyPI Trusted Publishing (OIDC)** — no PyPI password or token is required locally.

Whenever you are ready to release a new version (e.g., `0.1.1` or `0.2.0`):

1. **Bump the version in BOTH files (must match exactly):**
   - `pyproject.toml` → `version = "0.1.1"`
   - `sklearn_ojanvu/version.py` → `__version__ = "0.1.1"`
   - `sklearn_ojanvu/client.py` → `"User-Agent": "sklearn-ojanvu/0.1.1"` *(optional, good practice)*

2. **Run tests locally to verify nothing broke:**
   ```bash
   pytest -v
   ```

3. **Commit and push your changes to `main`:**
   ```bash
   git add pyproject.toml sklearn_ojanvu/version.py
   git commit -m "Bump version to v0.1.1"
   git push origin main
   ```

4. **Create and push the matching `v*` Git tag (triggers PyPI CI/CD):**
   ```bash
   git tag v0.1.1
   git push origin v0.1.1
   ```

5. **Verify the release:**
   - Watch the **Publish to PyPI** workflow under GitHub **Actions**.
   - Once green (~1 minute), the new version is live at https://pypi.org/project/sklearn-ojanvu/ (`pip install --upgrade sklearn-ojanvu`).

### Versioning Convention (SemVer)
- **Patch (`0.1.0 -> 0.1.1`):** Bug fixes, tuning improvements, docs updates.
- **Minor (`0.1.0 -> 0.2.0`):** New drop-in estimators, new LangChain/LlamaIndex features (backwards-compatible).
- **Major (`0.x -> 1.0.0`):** Stable public v1 API or breaking changes.

> **Note:** PyPI never allows overwriting an existing version number. Always bump `pyproject.toml` + `version.py` before pushing a new `v*` tag.
