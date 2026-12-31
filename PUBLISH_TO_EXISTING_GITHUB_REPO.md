# Publish this integrated workspace to the existing Brain-to-Text GitHub repository

The integrated files are prepared to replace/update the contents of the existing public repository `abhijith48070-byte/brain-to-text-research`. This folder is not authenticated to GitHub, so the push must be performed from your Mac using your GitHub login.

1. Download and extract this ZIP.
2. In Terminal, run the following commands (edit the first path only if you extracted somewhere other than Downloads):

```bash
cd ~/Downloads
# Clone the existing repository, preserving its Git history.
git clone https://github.com/abhijith48070-byte/brain-to-text-research.git brain-to-text-research-publish
cd brain-to-text-research-publish

# Copy the prepared integrated project over the clone.
# If the extracted folder has a different name, update the source path.
rsync -av --delete --exclude='.git' ~/Downloads/NeuroBridge_publish/ ./

git status --short
```

3. Review `git status`. Then commit and push:

```bash
git add -A
git commit -m "Integrate NeuroBridge neural research workspace"
git push origin main
```

If the repository's default branch is `master` rather than `main`, use `git push origin master`. If GitHub prompts for authentication, complete its browser/device login flow; do not paste a password or personal access token into chat.

The `rsync --delete` command removes files in the clone that are not in the prepared integrated workspace. The original Brain-to-Text source files and history are preserved in the prepared workspace, but review the diff before committing.
