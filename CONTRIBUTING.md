# How we work together

We use three kinds of branches:

```
feature/<your-task>  ──PR──▶  develop  ──PR──▶  main
```

- **main**: the final, working version. Nobody pushes to it directly.
- **develop**: where finished features come together. Changes arrive only by Pull Request.
- **feature/...**: one branch per task, owned by whoever does the task.

Every change reaches `develop` and `main` through a Pull Request (PR), and every PR
needs **1 approval** from another team member before it can be merged.

## Step by step

1. Get the latest `develop`:
   ```bash
   git checkout develop
   git pull
   ```
2. Make your branch (short name, lowercase, dashes):
   ```bash
   git checkout -b feature/eda-charts
   ```
3. Work, then commit small steps with clear messages:
   ```bash
   git add <files>
   git commit -m "Add churn class distribution chart"
   ```
4. Push your branch:
   ```bash
   git push -u origin feature/eda-charts
   ```
5. On GitHub, click **Compare & pull request**. Check that the base is **develop**.
   Fill in the template (what, why, how to test).
6. Ask a teammate to review. Fix anything they ask for by committing and pushing again
   to the same branch.
7. After approval, click **Merge pull request** (use "Create a merge commit").
   Do not delete the branch: the teacher wants to see the branch history.

## Releasing to main

When `develop` works and is ready to show, open a PR from **develop** into **main**,
get 1 approval, and merge it.

## Rules

- Commit from **your own** GitHub account. The teacher checks that everyone contributed.
- Never change the dataset CSV in `data/`, and never commit passwords or tokens.
- Keep code simple and add short comments so everyone can follow it.
- If `git pull` shows a conflict and you are stuck, ask in the group before forcing anything.
  Never use `git push --force` on `develop` or `main`.
