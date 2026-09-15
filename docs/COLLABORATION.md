# Deep Learning Portfolio Engine Collaboration Guide

This project is designed for two partners working together.

## Recommended GitHub Permissions

Add both partners as repository collaborators.

Recommended access:

- Project owner: `Admin`
- Project partner: `Write` or `Maintain`

Use `Maintain` if you want your partner to manage issues, branches, and pull requests. Use `Write` if you only want them to push code and open pull requests.

## Recommended GitHub Settings

After creating the GitHub repo:

1. Go to **Settings -> Collaborators** and add your partner.
2. Go to **Settings -> Branches**.
3. Add a branch protection rule for `main`.
4. Enable:
   - Require a pull request before merging
   - Require approvals
   - Do not allow force pushes
   - Do not allow deletions

This keeps the final branch stable while both partners can still work freely on feature branches.

## How Both Partners Should Work

```text
main
  stable version for submission

dev
  active combined work

feature/*
  separate branches for each task
```

Normal flow:

```text
feature branch -> pull request -> dev -> tested milestone -> main
```

## Suggested First Issues

Create these GitHub issues after the repo is online:

1. Set up Week 1 data ingestion pipeline
2. Add technical indicators
3. Build baseline backtesting engine
4. Add risk analytics metrics
5. Build first Streamlit dashboard shell
6. Add Random Forest baseline model
7. Add LSTM model
8. Add portfolio optimization module
9. Prepare project report outline

## Conflict Rule

If both partners edit the same file, merge the smaller change first and then rebase or update the other branch from `dev`.

## Review Rule

Every pull request should answer:

- What changed?
- How was it checked?
- Does it affect model results or backtesting?
- Is there any risk of future data leakage?
