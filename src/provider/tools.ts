import type { Tool } from '@earendil-works/pi-ai';
import type { WarpTool } from '../runtime/types.js';

export function convertTools(tools: Tool[] = []): WarpTool[] {
  const names = new Set<string>();
  return tools.map(tool => {
    if (!tool.name || names.has(tool.name)) throw new Error(`Invalid or duplicate tool name: ${tool.name}`);
    names.add(tool.name);
    if (tool.constrainedSampling && (tool.constrainedSampling.type === 'grammar' || tool.constrainedSampling.strict === 'require')) {
      throw new Error(`Unsupported capability: required constrained sampling for tool ${tool.name}`);
    }
    if (!tool.parameters || typeof tool.parameters !== 'object' || Array.isArray(tool.parameters)) throw new Error(`Tool schema must be an object: ${tool.name}`);
    return { name: tool.name, description: tool.description, parameters: structuredClone(tool.parameters) as unknown as Record<string, unknown> };
  });
}
