import {
  INVALID_CREDENTIAL_CODE,
  LlmAdapter,
  type GenerateOptions,
  type LlmModelInfo,
  type LlmProviderInfo,
  type LlmResolvedModelInfo,
  type StreamChunk,
} from '@deepseek-ai/dsh-llm';
import { AgyModelCatalog } from './catalog.js';
import { probeCliAccount } from './cli-account.js';
import { LoopbackMcpBridge } from './mcp-bridge.js';
import type { ImageBytesLoader } from './session-sync.js';
import type { ResolvedAgyAcpConfig } from './types.js';
import { AgyWorkerPool } from './worker-pool.js';

interface Runtime {
  key?: string;
  catalog: AgyModelCatalog;
  pool: AgyWorkerPool;
  active: number;
  stale: boolean;
}

/** Reject both warm recovery and cold transcript replay across known account boundaries. */
function checkHistory(options: GenerateOptions, key: string): void {
  for (const message of options.messages) {
    if (message.role !== 'assistant') continue;
    const state = message.source?.replayState as { response?: {
      version?: number; acpSessionId?: string; accountKey?: string;
    } } | undefined;
    const replay = state?.response;
    const agyReplay = replay?.version === 1 && !!replay.acpSessionId;
    if (!agyReplay && message.source?.provider !== options.provider) continue;
    if (!agyReplay || replay.accountKey !== key) {
      throw new Error('This chat belongs to a different or unverified AGY account. Switch back or start a new chat.');
    }
  }
}

/** Native DeepSeek Harness adapter backed exclusively by the official Antigravity CLI. */
export class AgyAcpAdapter extends LlmAdapter {
  readonly #getConfig: () => ResolvedAgyAcpConfig;
  readonly #mcpBridge: LoopbackMcpBridge;
  readonly #loadImage?: ImageBytesLoader;
  readonly #follow: boolean;
  #runtime: Runtime;
  #checking: Promise<void> = Promise.resolve();
  readonly #labels = new Map<string, number>();
  #lastAccount?: string;
  #lastTierName?: string;
  #onCatalogError?: (error: string | undefined) => void;
  #onTierUpdated?: (tierName: string | undefined) => void;

  constructor(opts: {
    getConfig: () => ResolvedAgyAcpConfig;
    catalog?: AgyModelCatalog;
    mcpBridge?: LoopbackMcpBridge;
    loadImage?: ImageBytesLoader;
    onCatalogError?: (error: string | undefined) => void;
    onTierUpdated?: (tierName: string | undefined) => void;
  }) {
    super();
    this.#getConfig = opts.getConfig;
    this.#follow = opts.getConfig().followCliAccount === true;
    this.#mcpBridge = opts.mcpBridge ?? new LoopbackMcpBridge();
    this.#loadImage = opts.loadImage;
    this.#onCatalogError = opts.onCatalogError;
    this.#onTierUpdated = opts.onTierUpdated;
    this.#runtime = this.#createRuntime(undefined, this.#follow ? undefined : opts.catalog);
    this.#lastTierName = this.catalog.tier?.name;
  }

  #createRuntime(key?: string, catalog = new AgyModelCatalog({
    cacheDir: this.#getConfig().cacheDir,
    memoryOnly: this.#follow,
    getMaxContextWindow: () => this.#getConfig().maxContextWindow,
  })): Runtime {
    const pool = new AgyWorkerPool({
      getConfig: this.#getConfig, mcpBridge: this.#mcpBridge, catalog,
      loadImage: this.#loadImage, accountKey: key,
      beforeQueuedTurn: key ? async () => {
        // The login may have changed while this turn waited for its slot.
        const checked = await this.#acquire();
        checked.active--;
        if (checked !== runtime) throw new Error('AGY account changed while waiting. Retry in a new chat.');
      } : undefined,
      assertCurrent: key ? () => {
        if (runtime.stale || runtime !== this.#runtime) {
          throw new Error('AGY account is no longer verified. Check the CLI login and retry.');
        }
      } : undefined,
    });
    const runtime: Runtime = { key, pool, catalog, active: 0, stale: false };
    return runtime;
  }

  get catalog(): AgyModelCatalog {
    return this.#runtime.catalog;
  }

  // Serialize identity checks and swaps. A later caller must not inherit a
  // probe that started before the user switched accounts.
  async #checkAccount(): Promise<Runtime> {
    const current = this.#runtime;
    let key: string | undefined;
    let failure: unknown;
    try {
      key = await probeCliAccount(this.#getConfig());
    } catch (err) {
      failure = err;
    }
    if (current.key !== key || current.stale) {
      if (current.active) {
        current.stale = true;
        throw failure ?? new Error('AGY login changed during a request. Wait for it to finish and retry in a new chat.');
      }
      await current.pool.dispose();
      this.#runtime = this.#createRuntime(key);
      this.#notifyTierIfChanged();
    }
    if (failure) throw failure;
    return this.#runtime;
  }

  #acquire(): Promise<Runtime> {
    if (!this.#follow) {
      this.#runtime.active++;
      return Promise.resolve(this.#runtime);
    }
    const next = this.#checking.then(async () => {
      const runtime = await this.#checkAccount();
      runtime.active++;
      return runtime;
    });
    this.#checking = next.then(() => {}, () => {});
    return next;
  }

  get accountLabel(): string | undefined {
    const key = this.#runtime.key;
    if (!key || this.#runtime.stale) return undefined;
    if (!this.#labels.has(key)) this.#labels.set(key, this.#labels.size + 1);
    return `CLI #${this.#labels.get(key)}`;
  }

  override providerInfo(provider: string): LlmProviderInfo {
    const cfg = this.#getConfig();
    const tierName = this.catalog.tier?.name;
    const displayName =
      tierName && cfg.providerName === 'Antigravity (AGY ACP)'
        ? `Antigravity (${tierName})`
        : cfg.providerName;
    const label = this.accountLabel;
    return { id: provider, name: label ? `${displayName} · ${label}` : displayName };
  }

  async #loadCatalog(): Promise<AgyModelCatalog> {
    const runtime = await this.#acquire();
    try {
      await runtime.pool.ensureCatalogLoaded();
      if (this.#follow && !runtime.catalog.snapshot?.rawModels.length) {
        throw new Error('AGY returned no models. Check the CLI login and network, then retry.');
      }
      this.#notifyTierIfChanged();
      this.#onCatalogError?.(undefined);
      return runtime.catalog;
    } catch (err) {
      if (this.#follow) runtime.stale = true;
      throw err;
    } finally {
      runtime.active--;
    }
  }

  override async listModels(provider: string): Promise<readonly LlmModelInfo[]> {
    try {
      return (await this.#loadCatalog()).toLlmModelInfos(provider);
    } catch (err) {
      this.#onCatalogError?.(err instanceof Error ? err.message : String(err));
      return this.#follow ? [] : this.catalog.toLlmModelInfos(provider);
    }
  }

  #notifyTierIfChanged(): void {
    const nextTier = this.catalog.tier?.name;
    const label = this.accountLabel;
    if (nextTier !== this.#lastTierName || label !== this.#lastAccount) {
      this.#lastAccount = label;
      this.#lastTierName = nextTier;
      this.#onTierUpdated?.(nextTier);
    }
  }

  override async resolveModel(
    provider: string,
    model: string,
    signal?: AbortSignal,
  ): Promise<LlmResolvedModelInfo> {
    signal?.throwIfAborted();
    if (this.#follow || !this.catalog.snapshot) {
      let abort: (() => void) | undefined;
      try {
        const load = this.#loadCatalog();
        const catalog = signal ? await Promise.race([load, new Promise<never>((_, reject) => {
          abort = () => reject(signal.reason);
          signal.addEventListener('abort', abort, { once: true });
        })]) : await load;
        return catalog.toResolvedModelInfo(provider, model);
      } catch (err) {
        if (signal?.aborted) throw err;
        this.#onCatalogError?.(err instanceof Error ? err.message : String(err));
        if (this.#follow) throw err;
      } finally {
        if (abort) signal?.removeEventListener('abort', abort);
      }
    }
    return this.catalog.toResolvedModelInfo(provider, model);
  }

  override stream(options: GenerateOptions): AsyncIterable<StreamChunk> {
    return this.#follow ? this.#checkedStream(options) : this.#runtime.pool.stream(options);
  }

  async *#checkedStream(options: GenerateOptions): AsyncGenerator<StreamChunk> {
    options.signal?.throwIfAborted();
    // If a preceding turn finishes during login --status, its slot lock may
    // already be gone by the time pool.stream runs. Recheck that boundary too.
    const preceding = this.#runtime.active > 0;
    const runtime = await this.#acquire();
    try {
      options.signal?.throwIfAborted();
      checkHistory(options, runtime.key!);
      try {
        yield* runtime.pool.stream(options, preceding);
        this.#onCatalogError?.(undefined);
      } catch (err) {
        if (err instanceof Error && (('code' in err && err.code === INVALID_CREDENTIAL_CODE) ||
          /authentication required|unauthenticated|not signed in|network|unexpected EOF|ECONN|timed out|ENOTFOUND/i.test(err.message))) {
          runtime.stale = true;
        }
        throw err;
      }
    } finally {
      runtime.active--;
      this.#notifyTierIfChanged();
    }
  }

  async dispose(): Promise<void> {
    await this.#checking?.catch(() => {});
    await this.#runtime.pool.dispose();
    await this.#mcpBridge.close();
  }
}
