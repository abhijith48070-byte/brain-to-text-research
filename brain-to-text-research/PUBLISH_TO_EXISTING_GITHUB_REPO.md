# Publish NeuroBridge to the existing public repository

Target: `https://github.com/abhijith48070-byte/brain-to-text-research`

The prepared folder is not authenticated to GitHub. Run these commands on your Mac to publish while keeping the existing Git history and creating a remote backup branch first.

## 1. Extract the release ZIP

Download `NeuroBridge_Final_Release.zip`, then in Terminal:

```bash
cd ~/Downloads
unzip -o NeuroBridge_Final_Release.zip
```

This creates `~/Downloads/NeuroBridge`.

## 2. Clone the existing repository and back it up

```bash
cd ~/Downloads
git clone https://github.com/abhijith48070-byte/brain-to-text-research.git brain-to-text-research-publish
cd brain-to-text-research-publish

git switch -c backup/pre-neurobridge-integration
git push -u origin backup/pre-neurobridge-integration
git switch main
```

If the default branch is not `main`, use the branch shown by `git branch -r`.

## 3. Replace the working tree with the prepared release

```bash
rsync -av --delete --exclude='.git' ~/Downloads/NeuroBridge/ ./
```

The command updates tracked project content and removes stale files not present in the prepared release. `.git` is explicitly excluded, so Git history and remotes remain intact. A remote backup branch was pushed in step 2.

## 4. Review before publishing

```bash
git status --short
git diff --check
git diff --stat
```

Inspect the changes. Do not proceed if you see credentials, private recordings, or files you do not intend to publish.

## 5. Commit and push

```bash
git add -A
git commit -m "Integrate NeuroBridge neural research workspace"
git push origin main
```

Complete GitHub's browser/device authentication if prompted. Never paste a password or personal access token into ChatGPT.

## 6. Verify the public release

Refresh the repository page and confirm that the README describes NeuroBridge and that `neural_lab.py`, `intentcore/`, `neurobridge/`, `bridge/`, `.github/workflows/`, and the research documentation are visible.
