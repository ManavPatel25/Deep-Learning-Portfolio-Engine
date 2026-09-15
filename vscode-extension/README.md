# Deep Learning Portfolio Engine Nemotron

A VS Code extension for using hosted NVIDIA Nemotron to propose changes to Deep Learning Portfolio Engine files.

## Use

1. Open `vscode-extension` in VS Code.
2. Press `F5` to launch an Extension Development Host.
3. In the new window, open a project file.
4. Run `Deep Learning Portfolio Engine: Set NVIDIA NIM API Key` from the Command Palette and enter the key.
5. Run `Deep Learning Portfolio Engine: Ask Nemotron to Edit Active File`.
6. Describe the change, review the diff, and choose `Apply` only when it is correct.

The key is stored in VS Code `SecretStorage`. It is never written to the repository.

## Settings

- `deepLearningPortfolioEngineNemotron.model`: exact model ID available to your NVIDIA account.
- `deepLearningPortfolioEngineNemotron.baseUrl`: defaults to `https://integrate.api.nvidia.com/v1`.

## Development

```powershell
npm install
npm run compile
npm test
```
