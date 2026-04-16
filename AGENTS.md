# Repository Agent Rules

This repository uses `main` as the default branch on GitHub.

Git workflow rules:

- do not push directly to `main`
- create a dedicated work branch for each coherent change
- publish branches with `git push -u origin <branch-name>`
- merge changes through GitHub pull requests into `main`
- delete merged work branches from both local and remote after merge
- when adopting an existing remote tree, move its prior top-level contents into
  `archive/` before merging the current refactor tree

Refactor workflow rules:

- treat `~/research/legacy/diffusion-turb-raw` as a read-only historical
  reference
- keep refactor work in this repository and package code under
  `src/diffusion_turb`
- use `environment.dev.yml` for the local Python 3.11 refactor environment
- keep `environment.yml` in this workspace as the study environment snapshot
