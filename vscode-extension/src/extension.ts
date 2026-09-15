import * as https from 'https';
import * as vscode from 'vscode';

const apiKeySecret = 'deep-learning-portfolio-engine.nimApiKey';

type ChatResponse = { choices?: Array<{ message?: { content?: string } }> };

function getChatCompletionsUrl(baseUrl: string): URL {
	const parsed = new URL(baseUrl);
	if (parsed.pathname === '' || parsed.pathname === '/') parsed.pathname = '/v1/';
	else if (!parsed.pathname.endsWith('/')) parsed.pathname += '/';
	return new URL('chat/completions', parsed);
}

function postChatCompletion(baseUrl: string, apiKey: string, model: string, prompt: string): Promise<string> {
	const url = getChatCompletionsUrl(baseUrl);
	const body = JSON.stringify({ model, messages: [{ role: 'user', content: ['Return only the complete replacement contents of the file.', 'Do not use Markdown fences or explanations.', prompt].join('\n\n') }], temperature: 0.2, max_tokens: 4096 });
	return new Promise((resolve, reject) => {
		const request = https.request(url, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body), Authorization: `Bearer ${apiKey}` } }, response => {
			let data = '';
			response.setEncoding('utf8');
			response.on('data', chunk => data += chunk);
			response.on('end', () => {
				if ((response.statusCode ?? 500) >= 400) return reject(new Error(`NIM request failed (${response.statusCode}): ${data}`));
				try {
					const content = (JSON.parse(data) as ChatResponse).choices?.[0]?.message?.content;
					if (!content) return reject(new Error('NIM returned no file contents.'));
					resolve(content.replace(/^```[a-zA-Z0-9_-]*\n?/, '').replace(/\n?```$/, ''));
				} catch { reject(new Error('NIM returned invalid JSON.')); }
			});
		});
		request.on('error', reject);
		request.write(body);
		request.end();
	});
}

export function activate(context: vscode.ExtensionContext) {
	context.subscriptions.push(
		vscode.commands.registerCommand('deep-learning-portfolio-engine-nemotron.setApiKey', async () => {
			const apiKey = await vscode.window.showInputBox({ prompt: 'Enter your NVIDIA NIM API key', password: true, ignoreFocusOut: true });
			if (apiKey) {
				await context.secrets.store(apiKeySecret, apiKey);
				vscode.window.showInformationMessage('NVIDIA NIM API key saved securely.');
			}
		}),
		vscode.commands.registerCommand('deep-learning-portfolio-engine-nemotron.editActiveFile', async () => {
			const editor = vscode.window.activeTextEditor;
			if (!editor) return void vscode.window.showErrorMessage('Open a file before asking Nemotron to edit it.');
			const request = await vscode.window.showInputBox({ prompt: `What should Nemotron change in ${editor.document.fileName}?` });
			if (!request) return;
			const apiKey = await context.secrets.get(apiKeySecret);
			if (!apiKey) return void vscode.window.showErrorMessage('Set your NVIDIA NIM API key first.');
			try {
				const configuration = vscode.workspace.getConfiguration('deepLearningPortfolioEngineNemotron');
				const proposed = await postChatCompletion(
					configuration.get('baseUrl', 'https://integrate.api.nvidia.com/v1'), apiKey,
					configuration.get('model', 'nvidia/llama-3.1-nemotron-ultra-253b-v1'),
					`User request: ${request}\n\nFile path: ${editor.document.fileName}\n\nCurrent file:\n${editor.document.getText()}`,
				);
				const proposedDocument = await vscode.workspace.openTextDocument({ content: proposed, language: editor.document.languageId });
				await vscode.commands.executeCommand('vscode.diff', editor.document.uri, proposedDocument.uri, 'Nemotron proposed changes');
				const choice = await vscode.window.showInformationMessage('Review the Nemotron diff. Apply the proposed file contents?', 'Apply', 'Cancel');
				if (choice === 'Apply') {
					await editor.edit(edit => edit.replace(new vscode.Range(editor.document.positionAt(0), editor.document.positionAt(editor.document.getText().length)), proposed));
					vscode.window.showInformationMessage('Nemotron changes applied.');
				}
			} catch (error) {
				vscode.window.showErrorMessage(error instanceof Error ? error.message : String(error));
			}
		}),
	);
}

export function deactivate() {}
