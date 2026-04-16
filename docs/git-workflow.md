# git workflow

## Default rules

- use `main` as the default branch on GitHub
- do not push directly to `main`
- create a work branch for each task or refactor slice
- publish work branches with `git push -u origin <branch-name>`
- merge changes through GitHub pull requests only
- delete merged work branches from both local and remote after merge

## Adopting an existing remote repository

Use this flow when the GitHub repository already exists and contains unrelated
or obsolete files that should be kept but moved out of the top level.

### 1. Attach and inspect the remote

```bash
git remote add origin https://github.com/jiyeon914/diffusion-turb.git
git fetch origin
git branch -r
```

### 2. Rename the remote default branch from `master` to `main`

Create a local branch from `origin/master` and publish it as `origin/main`.

```bash
git switch -c main origin/master
git push -u origin main
```

Then update the GitHub repository settings so `main` becomes the default branch.
Keep `master` until the migration is complete, then decide whether to retain or
delete it.

### 3. Archive the current remote top-level contents

Create a branch from the remote default branch and move its tracked files under
an archive directory before merging the refactor tree.

```bash
git switch -c remote-main-archive origin/main
mkdir -p archive/original-main
git ls-tree --name-only -z HEAD | xargs -0 -I{} git mv "{}" archive/original-main/
git commit -m "Archive existing main contents under archive/original-main"
git push -u origin remote-main-archive
```

### 4. Merge the refactor tree through a work branch

Create a dedicated integration branch from the current local work, merge the
archive branch with unrelated histories allowed, resolve conflicts if any, and
push that branch.

```bash
git switch -c integrate-origin-main
git merge --allow-unrelated-histories remote-main-archive
git push -u origin integrate-origin-main
```

Open a pull request from `integrate-origin-main` into `main`.

## Daily work after migration

Start each change on a fresh branch from `main`.

```bash
git switch main
git pull --ff-only origin main
git switch -c <branch-name>
```

Publish the branch and keep upstream tracking.

```bash
git push -u origin <branch-name>
```

Open a pull request from `<branch-name>` into `main`.

After the pull request is merged, delete the merged branch on GitHub and clean
up the local branch as well.

```bash
git push origin --delete <branch-name>
git branch -d <branch-name>
```

## Notes

- keep archival moves separate from refactor changes when possible
- prefer one topic branch per coherent change set
- if a branch exists on both local and remote, keep the names identical
