import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createElement, type ReactNode } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

const fixture = vi.hoisted(() => ({
  state: {} as Record<string, any>,
  busy: false,
  assistEnabled: false,
  external: false,
  dailyReserved: false,
  desktop: true,
  invoke: vi.fn(),
  install: vi.fn(),
  restart: vi.fn(),
  save: vi.fn(),
  clear: vi.fn(),
  warning: vi.fn(),
  error: vi.fn(),
  suspend: vi.fn(),
  resume: vi.fn(),
  download: vi.fn(),
  check: vi.fn(),
  platformCanInstall: true,
  FallbackUpdateError: class extends Error {
    fallbackDir: string;

    constructor(message: string, fallbackDir: string) {
      super(message);
      this.fallbackDir = fallbackDir;
    }
  },
}));

vi.mock('@tauri-apps/api/core', () => ({ invoke: fixture.invoke }));
vi.mock('@/stores/appStore', () => ({
  useAppStore: Object.assign(
    (select?: (state: any) => unknown) => select ? select(fixture.state) : fixture.state,
    { getState: () => fixture.state },
  ),
}));
vi.mock('@/utils/paths', () => ({
  isTauri: () => fixture.desktop,
  detectPlatform: () => (fixture.platformCanInstall ? 'windows' : 'linux'),
  isLinuxOS: () => !fixture.platformCanInstall,
  isWindowsOS: () => fixture.platformCanInstall,
  isWaylandSession: () => !fixture.platformCanInstall,
}));
vi.mock('@/services/explorationService', () => ({
  explorationOwnsWindow: () => fixture.busy,
  explorationEnabled: () => fixture.assistEnabled,
  dailyWindowReserved: () => fixture.dailyReserved,
  suspendExplorationForUpdate: fixture.suspend,
  resumeExplorationAfterUpdate: fixture.resume,
}));
vi.mock('@/i18n', () => ({
  default: { t: (key: string) => key },
  getInterfaceLangKey: () => 'zh-CN',
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));
vi.mock('sonner', () => ({ toast: { warning: fixture.warning, error: fixture.error, info: vi.fn() } }));
vi.mock('@/utils/logger', () => ({
  loggers: { app: { info: vi.fn(), warn: vi.fn(), error: vi.fn() } },
}));
vi.mock('@/services/configService', () => ({ backupConfigBeforeUpdate: vi.fn() }));
vi.mock('@/services/proxyService', () => ({ proxySettingsForUpdateDownload: () => undefined }));
vi.mock('@/services/updateService', async importOriginal => {
  const actual = await importOriginal<typeof import('../src/services/updateService')>();
  return {
    installUpdate: fixture.install,
    restartApp: fixture.restart,
    saveUpdateCompleteInfo: fixture.save,
    clearPendingUpdateInfo: fixture.clear,
    downloadUpdate: fixture.download,
    getUpdateSavePath: async () => 'cache/update.zip',
    savePendingUpdateInfo: vi.fn(),
    isExecutableInstaller: () => fixture.external,
    isDebugVersion: () => false,
    isActionableGitHubError: actual.isActionableGitHubError,
    MIRRORCHYAN_ERROR_CODES: actual.MIRRORCHYAN_ERROR_CODES,
    FallbackUpdateError: fixture.FallbackUpdateError,
    checkAndPrepareDownload: fixture.check,
    platformHasInstallableUpdate: () => fixture.platformCanInstall,
  };
});
vi.mock('../src/components/ui/Modal', () => ({
  ModalPortal: ({ children }: { children: ReactNode }) => children,
  // DialogFrame 依赖这个 hook；Settings 分区渲染了指南弹窗，缺了它会直接抛错。
  useModalFocusTrap: () => () => true,
}));

import {
  applyUpdateAndRestart,
  checkForSilentUpdate,
  checkForUpdateNow,
  hasActionableUpdateAttention,
  scheduleAutoUpdateChecks,
  setAutoTaskLaunchPending,
  startUpdateDownload,
  tryAutoInstallUpdate,
  updateStatusTranslationKey,
} from '../src/services/silentUpdater';
import {
  handleUpdateIndicatorAction,
  TopBarUpdateIndicator,
  updateIndicatorState,
} from '../src/components/TopBarUpdateIndicator';
import { UpdatePanel } from '../src/components/UpdatePanel';
import { InstallErrorAlert } from '../src/components/UpdateInfoCard';
import { UpdateSection } from '../src/components/settings/UpdateSection';
import type { UpdateInfo } from '../src/stores/types';
import zhCN from '../src/i18n/locales/zh-CN';
import zhTW from '../src/i18n/locales/zh-TW';
import enUS from '../src/i18n/locales/en-US';
import jaJP from '../src/i18n/locales/ja-JP';
import koKR from '../src/i18n/locales/ko-KR';

beforeEach(() => {
  vi.clearAllMocks();
  fixture.busy = false;
  fixture.assistEnabled = false;
  fixture.external = false;
  fixture.dailyReserved = false;
  fixture.desktop = true;
  // 暂停常驻辅助成功后窗口就不再被它占用，用来复现真实的「暂停 → 安装」流程。
  fixture.suspend.mockImplementation(async () => {
    fixture.busy = false;
    return true;
  });
  fixture.resume.mockImplementation(() => {
    fixture.busy = true;
  });
  fixture.invoke.mockImplementation(async (cmd: string) => (cmd === 'begin_update_install' ? true : undefined));
  fixture.state = {
    downloadStatus: 'completed',
    installStatus: 'idle',
    downloadSavePath: 'cache/update.zip',
    downloadProgress: null,
    downloadError: null,
    installError: null,
    installFallbackDir: null,
    updateCheckLoading: false,
    basePath: 'C:/MaaPetit',
    instances: [],
    projectInterface: { name: 'MaaPetit', version: '0.2.1' },
    mirrorChyanSettings: { autoUpdate: false, channel: 'stable' },
    proxySettings: {},
    updateInfo: {
      hasUpdate: true,
      versionName: '0.2.2',
      releaseNote: 'notes',
      downloadUrl: 'https://example.invalid/update.zip',
    },
    setInstallStatus: (value: string) => { fixture.state.installStatus = value; },
    setDownloadStatus: (value: string) => { fixture.state.downloadStatus = value; },
    setInstallError: (value: string | null) => { fixture.state.installError = value; },
    setInstallFallbackDir: (value: string | null) => { fixture.state.installFallbackDir = value; },
    setUpdateCheckLoading: (value: boolean) => { fixture.state.updateCheckLoading = value; },
    setUpdateInfo: (value: unknown) => { fixture.state.updateInfo = value; },
    setShowUpdateDialog: vi.fn(),
    setDownloadError: vi.fn(),
    setDownloadSavePath: vi.fn(),
    setDownloadProgress: vi.fn(),
    resetDownloadState: vi.fn(),
    setSettingsTargetSection: vi.fn(),
    setCurrentPage: vi.fn(),
  };
  // 默认按「当前平台有可安装包」跑原有场景；Linux 相关的用例会自己翻转这个开关。
  fixture.platformCanInstall = true;
  vi.stubGlobal('navigator', { userAgent: 'Windows NT 10.0' });
  fixture.install.mockResolvedValue(true);
  fixture.restart.mockResolvedValue(undefined);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe('FQ-89-01 consistent update attention across surfaces', () => {
  const scenarios: {
    name: string;
    info: UpdateInfo;
    attention: boolean;
    reason?: string;
  }[] = [
    {
      name: 'up-to-date MirrorChyan result with an unreachable GitHub fallback',
      info: {
        hasUpdate: false,
        versionName: '0.2.1',
        releaseNote: '',
        githubError: { code: 'network', message: 'fixture GitHub network failure' },
      },
      attention: false,
    },
    {
      name: 'GitHub rate limit',
      info: {
        hasUpdate: false,
        versionName: '0.2.1',
        releaseNote: '',
        githubError: { code: 'rate_limited', message: 'fixture raw rate limit' },
      },
      attention: true,
      reason: 'mirrorChyan.githubRateLimited',
    },
    {
      name: 'invalid GitHub credentials',
      info: {
        hasUpdate: false,
        versionName: '0.2.1',
        releaseNote: '',
        githubError: { code: 'unauthorized', message: 'fixture raw authentication failure' },
      },
      attention: true,
      reason: 'mirrorChyan.githubTokenInvalid',
    },
    {
      name: 'an available update without a download URL and unreachable GitHub fallback',
      info: {
        hasUpdate: true,
        versionName: '0.2.2',
        releaseNote: '',
        githubError: { code: 'network', message: 'fixture GitHub network failure' },
      },
      attention: true,
      reason: 'mirrorChyan.noDownloadUrl',
    },
  ];

  it.each(scenarios)('$name', ({ info, attention, reason }) => {
    vi.stubEnv('DEV', false);
    fixture.state.downloadStatus = 'idle';
    fixture.state.updateInfo = info;
    fixture.state.projectInterface = {
      name: 'MaaPetit',
      version: '0.2.1',
      mirrorchyan_rid: 'fixture-project',
      github: 'https://github.com/example/fixture',
    };
    fixture.state.language = 'zh-CN';
    fixture.state.interfaceTranslations = { 'zh-CN': {} };

    const indicator = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'titlebar' }));
    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));
    const settings = renderToStaticMarkup(createElement(UpdateSection));

    expect(hasActionableUpdateAttention(info)).toBe(attention);
    expect(updateIndicatorState('idle', 'idle', info)).toBe(attention ? 'attention' : 'hidden');
    expect(updateStatusTranslationKey('idle', 'idle', info)).toBe(
      attention ? 'silentUpdate.attention' : 'silentUpdate.listening',
    );
    if (attention) {
      expect(indicator).toContain('data-update-state="attention"');
      for (const html of [panel, settings]) {
        expect(html).toContain('silentUpdate.attention');
        expect(html).toContain(reason);
        expect(html).not.toContain('mirrorChyan.upToDate');
      }
    } else {
      expect(indicator).toBe('');
      expect(panel).toBe('');
      expect(settings).toContain('silentUpdate.listening');
      expect(settings).toContain('mirrorChyan.upToDate');
      expect(settings).not.toContain('silentUpdate.attention');
    }
    expect(panel).not.toContain(info.githubError!.message);
    expect(settings).not.toContain(info.githubError!.message);
    expect(fixture.check).not.toHaveBeenCalled();
    expect(fixture.download).not.toHaveBeenCalled();
  });
});

describe('Linux has no installable update package', () => {
  beforeEach(() => {
    // 模拟 Linux：GitHub release 无 linux 资产、Mirror酱对 os=linux 返回 8001。
    fixture.platformCanInstall = false;
  });

  const linuxInfo: UpdateInfo = {
    hasUpdate: true,
    versionName: '0.2.7',
    releaseNote: '',
    // 实测：Mirror酱对 os=linux 直接返回 code 8001；GitHub release 里也没有 linux 资产。
    errorCode: 8001,
    errorMessage: 'resource not found',
  };

  it('does not raise attention for “no package for this platform”', () => {
    // 这正是修复的判据：Linux 上「该平台无资源」是常态，不该在状态栏亮黄标。
    expect(hasActionableUpdateAttention(linuxInfo)).toBe(false);
    expect(updateIndicatorState('idle', 'idle', linuxInfo)).toBe('hidden');
  });

  it('still raises attention for GitHub auth problems on Linux', () => {
    // 只有平台自身的原因被吞掉；可操作的凭据问题仍要提示。
    expect(
      hasActionableUpdateAttention({
        hasUpdate: false,
        versionName: '0.2.6',
        releaseNote: '',
        githubError: { code: 'unauthorized', message: 'fixture auth failure' },
      }),
    ).toBe(true);
  });

  it('keeps the original semantics on platforms that ship packages', () => {
    // 同一份「有更新但没有下载链接」在 Windows 上仍然需要提示 ——
    // 说明上面那条的差异确实来自平台判断，而不是断言写宽了。
    const windowsInfo: UpdateInfo = { hasUpdate: true, versionName: '0.2.7', releaseNote: '' };
    try {
      fixture.platformCanInstall = true;
      expect(hasActionableUpdateAttention(windowsInfo)).toBe(true);
      expect(hasActionableUpdateAttention(linuxInfo)).toBe(true);
    } finally {
      fixture.platformCanInstall = false;
    }
    expect(hasActionableUpdateAttention(windowsInfo)).toBe(false);
  });
});

describe('manual update install controller with auto-update removed', () => {
  it.each(['task', 'dailyWindow'])('refuses to interrupt %s', async kind => {
    fixture.state.instances = kind === 'task' ? [{ isRunning: true }] : [];
    fixture.dailyReserved = kind === 'dailyWindow';

    await applyUpdateAndRestart();

    expect(fixture.suspend).not.toHaveBeenCalled();
    expect(fixture.warning).toHaveBeenCalledOnce();
    expect(fixture.install).not.toHaveBeenCalled();

    fixture.warning.mockClear();
    await expect(tryAutoInstallUpdate()).resolves.toBe(false);
    expect(fixture.warning).not.toHaveBeenCalled();
    expect(fixture.install).not.toHaveBeenCalled();
  });

  it('pre-empts the resident assist for a manual install instead of refusing', async () => {
    // 用户点了「安装」而只有常驻辅助在跑：不该再弹「请先关闭」把请求挡回去。
    fixture.busy = true;

    await applyUpdateAndRestart();

    expect(fixture.suspend).toHaveBeenCalledOnce();
    expect(fixture.warning).not.toHaveBeenCalled();
    expect(fixture.install).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
  });

  it('refuses automatic install even when idle or only assist is running', async () => {
    await expect(tryAutoInstallUpdate()).resolves.toBe(false);
    await expect(applyUpdateAndRestart({ automatic: true })).resolves.toBe(false);

    fixture.busy = true;
    await expect(tryAutoInstallUpdate()).resolves.toBe(false);
    await expect(applyUpdateAndRestart({ automatic: true })).resolves.toBe(false);

    expect(fixture.suspend).not.toHaveBeenCalled();
    expect(fixture.warning).not.toHaveBeenCalled();
    expect(fixture.install).not.toHaveBeenCalled();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('pre-empts the assist while it is only enabled (starting / waiting)', async () => {
    // 还没置 needsStop：轮询随时会拉起任务，仍要先暂停再抢安装锁。
    fixture.assistEnabled = true;

    await applyUpdateAndRestart();

    expect(fixture.suspend).toHaveBeenCalledOnce();
    expect(fixture.install).toHaveBeenCalledOnce();
  });

  it('does not re-enter the install when pausing the assist triggers concurrent calls', async () => {
    // 暂停中途即使发生重入调用，也必须被 applying 锁挡住。
    fixture.busy = true;
    fixture.suspend.mockImplementationOnce(async () => {
      fixture.busy = false;
      void tryAutoInstallUpdate();
      void applyUpdateAndRestart();
      return true;
    });

    await applyUpdateAndRestart();

    expect(fixture.suspend).toHaveBeenCalledOnce();
    expect(fixture.invoke.mock.calls.filter(([cmd]) => cmd === 'begin_update_install')).toHaveLength(1);
    expect(fixture.install).toHaveBeenCalledOnce();
    // 第二次调用提前返回，绝不能把安装中途的辅助恢复回去。
    expect(fixture.resume).not.toHaveBeenCalled();
  });

  it('retries begin_update_install only while a suspended task settles', async () => {
    fixture.busy = true;
    fixture.invoke.mockImplementation(async (cmd: string) => (cmd === 'begin_update_install' ? false : undefined));

    await expect(applyUpdateAndRestart()).resolves.toBe(false);

    const beginCalls = () => fixture.invoke.mock.calls.filter(([cmd]) => cmd === 'begin_update_install');
    expect(beginCalls()).toHaveLength(3);

    fixture.invoke.mockClear();
    fixture.suspend.mockClear();
    fixture.busy = false;
    await expect(applyUpdateAndRestart()).resolves.toBe(false);
    expect(beginCalls()).toHaveLength(1);
  });

  it('hands the window back when the install fails', async () => {
    fixture.busy = true;
    fixture.install.mockResolvedValueOnce(false);

    await expect(applyUpdateAndRestart()).resolves.toBe(false);

    expect(fixture.resume).toHaveBeenCalledOnce();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('hands the window back when an external installer takes over', async () => {
    fixture.busy = true;
    fixture.external = true;

    await expect(applyUpdateAndRestart()).resolves.toBe(true);

    expect(fixture.resume).toHaveBeenCalledOnce();
    expect(fixture.restart).not.toHaveBeenCalled();
  });

  it('serializes duplicate install triggers and restarts with afterUpdate guard', async () => {
    expect(fixture.install).not.toHaveBeenCalled();

    await Promise.all([applyUpdateAndRestart(), applyUpdateAndRestart()]);

    expect(fixture.install).toHaveBeenCalledOnce();
    expect(fixture.save).toHaveBeenCalledWith(expect.objectContaining({
      previousVersion: '0.2.1',
      newVersion: '0.2.2',
      releaseNote: 'notes',
    }));
    expect(fixture.clear).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
    expect(fixture.state.setShowUpdateDialog).not.toHaveBeenCalledWith(true);
  });

  it('reports install failure without restarting, skips auto-retry loop, and allows manual retry', async () => {
    fixture.install.mockRejectedValueOnce(new Error('fallback directory C:/new-version'));

    await applyUpdateAndRestart();

    expect(fixture.error).toHaveBeenCalledWith('fallback directory C:/new-version');
    expect(fixture.state.installStatus).toBe('failed');
    expect(fixture.restart).not.toHaveBeenCalled();

    await expect(tryAutoInstallUpdate()).resolves.toBe(false);
    expect(fixture.install).toHaveBeenCalledTimes(1);

    await applyUpdateAndRestart();
    expect(fixture.restart).toHaveBeenCalledOnce();
  });

  it('does not auto-install or restart after download completes when idle', async () => {
    fixture.state.downloadStatus = 'idle';
    fixture.download.mockResolvedValue({ success: true, actualSavePath: 'cache/update.zip' });

    await startUpdateDownload();
    await Promise.resolve();

    expect(fixture.state.downloadStatus).toBe('completed');
    expect(fixture.install).not.toHaveBeenCalled();
    expect(fixture.restart).not.toHaveBeenCalled();

    // 仅在用户显式手动安装时才执行安装与重启
    await expect(applyUpdateAndRestart()).resolves.toBe(true);
    expect(fixture.install).toHaveBeenCalledOnce();
    expect(fixture.restart).toHaveBeenCalledWith({ afterUpdate: true });
  });

  it('blocks manual install while autostart launch is pending and never auto-installs when settled', async () => {
    setAutoTaskLaunchPending(true);
    await expect(applyUpdateAndRestart()).resolves.toBe(false);
    expect(fixture.install).not.toHaveBeenCalled();
    expect(fixture.warning).toHaveBeenCalledOnce();

    fixture.warning.mockClear();
    setAutoTaskLaunchPending(false);
    await Promise.resolve();
    expect(fixture.install).not.toHaveBeenCalled();
    expect(fixture.restart).not.toHaveBeenCalled();
  });
});

describe('indicator states and exclusive placement', () => {
  it('renders a download ring and then the ready arrow without an automatic panel', () => {
    fixture.state.downloadStatus = 'downloading';
    fixture.state.downloadProgress = { totalSize: 100, progress: 42 };
    const ring = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'titlebar' }));

    expect(ring).toContain('stroke-dashoffset');
    expect(ring).toContain('data-update-state="downloading"');
    expect(ring).not.toContain('role="dialog"');

    fixture.state.downloadStatus = 'completed';
    const ready = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'titlebar' }));
    expect(ready).toContain('arrow-down-to-line');
    expect(ready).toContain('w-7 h-7 mx-0.5');
    expect(ready).toContain('focus-visible:outline-offset-[-2px]');
    expect(ready).toContain('style="outline-offset:-2px"');
    expect(ready).toContain('bg-accent/15 ring-1 ring-accent/30');
    expect(renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'tabbar' }))).toBe('');

    fixture.desktop = false;
    const fallback = renderToStaticMarkup(createElement(TopBarUpdateIndicator, { placement: 'tabbar' }));
    expect(fallback).toContain('data-testid="topbar-update"');
    expect(fallback).toContain('w-8 h-8');
    expect(updateIndicatorState('idle', 'idle')).toBe('hidden');
    expect(updateIndicatorState('completed', 'installing')).toBe('applying');
  });

  it('shows a visible attention state for blocked checks and missing download links', () => {
    expect(updateIndicatorState('idle', 'idle', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('attention');
    expect(updateIndicatorState('idle', 'idle', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
      errorCode: 1001,
    })).toBe('attention');
    expect(updateIndicatorState('idle', 'idle', {
      hasUpdate: false,
      versionName: '',
      releaseNote: '',
      githubError: { code: 'rate_limited', message: 'rate' },
    })).toBe('attention');
    expect(updateIndicatorState('failed', 'failed', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('failed');
  });

  it('opens recovery for errors and applies only from the ready state', () => {
    const openPanel = vi.fn();
    const apply = vi.fn();

    handleUpdateIndicatorAction('failed', openPanel, apply);
    expect(openPanel).toHaveBeenCalledOnce();
    expect(apply).not.toHaveBeenCalled();

    handleUpdateIndicatorAction('attention', openPanel, apply);
    expect(openPanel).toHaveBeenCalledTimes(2);
    expect(apply).not.toHaveBeenCalled();

    handleUpdateIndicatorAction('ready', openPanel, apply);
    expect(apply).toHaveBeenCalledOnce();
    expect(openPanel).toHaveBeenCalledTimes(2);
  });
});

describe('persistent installation recovery state', () => {
  it('stores a fallback directory and clears it when another download starts', async () => {
    const fallbackDir = 'C:/MaaPetit/v0.2.2';
    fixture.install.mockRejectedValueOnce(new fixture.FallbackUpdateError(
      `Fallback files are in ${fallbackDir}`,
      fallbackDir,
    ));

    await applyUpdateAndRestart();

    expect(fixture.state.installStatus).toBe('failed');
    expect(fixture.state.installError).toBe(`Fallback files are in ${fallbackDir}`);
    expect(fixture.state.installFallbackDir).toBe(fallbackDir);

    fixture.state.downloadStatus = 'idle';
    fixture.download.mockResolvedValueOnce({ success: true, actualSavePath: 'cache/new.zip' });
    await startUpdateDownload();
    expect(fixture.state.installFallbackDir).toBeNull();
  });

  it('prioritizes install failure in the settings status and exposes attention', () => {
    expect(updateStatusTranslationKey('failed', 'completed', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('silentUpdate.installFailed');
    expect(updateStatusTranslationKey('idle', 'completed', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('silentUpdate.ready');
    expect(updateStatusTranslationKey('idle', 'idle', {
      hasUpdate: true,
      versionName: 'v2',
      releaseNote: '',
    })).toBe('silentUpdate.attention');
  });

  it('renders fallback path and actions in the error alert and update panel', () => {
    const fallbackDir = 'C:/Users/player/AppData/Local/MaaPetit/cache/old/v0.2.2';
    const props = {
      error: 'The patch could not be applied.',
      fallbackDir,
      onRedownload: vi.fn(),
    };
    fixture.state.installStatus = 'failed';
    fixture.state.installError = props.error;
    fixture.state.installFallbackDir = fallbackDir;

    const alert = renderToStaticMarkup(createElement(InstallErrorAlert, props));
    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));

    for (const html of [alert, panel]) {
      expect(html).toContain(props.error);
      expect(html).toContain(fallbackDir);
      expect(html).toContain('silentUpdate.openDirectory');
      expect(html).toContain('silentUpdate.copyPath');
      expect(html).toContain('silentUpdate.redownload');
    }
  });

  it('hides the directory action on WebUI while keeping the path copy action', () => {
    fixture.desktop = false;
    const alert = renderToStaticMarkup(createElement(InstallErrorAlert, {
      error: 'The patch could not be applied.',
      fallbackDir: 'C:/MaaPetit/cache/old/v0.2.2',
      onRedownload: vi.fn(),
    }));

    expect(alert).not.toContain('silentUpdate.openDirectory');
    expect(alert).toContain('silentUpdate.copyPath');
  });

  it.each([
    [-7, 'mirrorChyan.errors.negative'],
    [9999, 'mirrorChyan.errors.unknown'],
  ])('maps update error code %s to a localized reason', (errorCode, expectedKey) => {
    fixture.state.updateInfo = {
      hasUpdate: false,
      versionName: '',
      releaseNote: '',
      errorCode,
      errorMessage: 'fixture detail',
    };
    fixture.state.downloadStatus = 'idle';

    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));

    expect(panel).toContain(expectedKey);
  });

  it('shows one download error and keeps the settings shortcut in a non-attention panel', () => {
    const downloadError = 'fixture download failed';
    fixture.state.downloadStatus = 'failed';
    fixture.state.downloadError = downloadError;

    const panel = renderToStaticMarkup(createElement(UpdatePanel, {
      anchorRef: { current: null },
      onClose: vi.fn(),
    }));

    expect(panel.split(downloadError)).toHaveLength(2);
    expect(panel).toContain('silentUpdate.settings');
  });

  it('shows the shared install alert from both recovery surfaces', async () => {
    const fs = await import('node:fs');
    const root = new URL('../src/', import.meta.url);
    const settings = fs.readFileSync(new URL('components/settings/UpdateSection.tsx', root), 'utf8');

    expect(settings).toMatch(/installStatus === 'failed' && installError && \([\s\S]*?<InstallErrorAlert\s+error=\{installError\}\s+fallbackDir=\{installFallbackDir\}/);
  });

  it('keeps recovery and attention copy in sync across all five locales', () => {
    const locales = [zhCN, zhTW, enUS, jaJP, koKR];
    const requiredKeys = [
      'attention',
      'installComplete',
      'installFailed',
      'openDirectory',
      'openPathFailed',
      'copyPath',
      'pathCopied',
      'copyPathFailed',
      'redownload',
      'retryInstall',
      'recheck',
      'settings',
    ];

    for (const locale of locales) {
      for (const key of requiredKeys) {
        expect(locale.silentUpdate).toHaveProperty(key);
      }
      expect(Object.keys(locale.silentUpdate).filter(key => requiredKeys.includes(key))).toEqual(requiredKeys);
    }
  });

  it('skips background checks when force is false and never auto-downloads on manual check', async () => {
    vi.stubEnv('DEV', false);
    const result = {
      hasUpdate: true,
      versionName: '0.2.2',
      releaseNote: 'notes',
      downloadUrl: 'https://example.invalid/update.zip',
      filename: 'update.zip',
    };
    fixture.check.mockResolvedValue(result);
    fixture.download.mockResolvedValue({ success: true, actualSavePath: 'cache/update.zip' });
    fixture.state.instances = [{ isRunning: true }];
    fixture.state.mirrorChyanSettings = { autoUpdate: false, channel: 'stable' };
    fixture.state.projectInterface.github = 'architect9331/MaaPetit';
    fixture.state.downloadStatus = 'idle';

    // 非手动强制检查直接跳过，不发网络请求
    await checkForSilentUpdate(false);
    expect(fixture.check).not.toHaveBeenCalled();
    expect(fixture.download).not.toHaveBeenCalled();

    // 手动检查仅更新版本信息，不自动开始下载
    await checkForSilentUpdate(true);
    expect(fixture.check).toHaveBeenCalledOnce();
    expect(fixture.state.updateInfo).toEqual(result);
    expect(fixture.download).not.toHaveBeenCalled();
  });

  it('omits any opt-out auto-update switch from settings and renders manual download button', () => {
    vi.stubEnv('DEV', false);
    fixture.state.downloadStatus = 'idle';
    fixture.state.updateInfo = {
      hasUpdate: true,
      versionName: '0.2.2',
      releaseNote: '',
      downloadUrl: 'https://example.invalid/update.zip',
    };
    fixture.state.projectInterface = {
      name: 'MaaPetit',
      version: '0.2.1',
      mirrorchyan_rid: 'fixture-project',
      github: 'https://github.com/example/fixture',
    };
    fixture.state.language = 'zh-CN';
    fixture.state.interfaceTranslations = { 'zh-CN': {} };

    const settings = renderToStaticMarkup(createElement(UpdateSection));
    expect(settings).toContain('mirrorChyan.channelStable');
    expect(settings).toContain('mirrorChyan.channelBeta');
    expect(settings).toContain('mirrorChyan.downloadNow');
    expect(settings).not.toContain('mirrorChyan.preparingDownload');
    expect(settings).not.toContain('aria-label="silentUpdate.autoUpdate"');
  });
});

describe('background scheduler disabled', () => {
  it('never runs checks on startup, timer ticks, focus, visibility, or reconnect events', async () => {
    vi.useFakeTimers();
    const start = 1_000_000;
    vi.setSystemTime(start);
    const target = Object.assign(new EventTarget(), { setInterval, clearInterval }) as unknown as Window;
    const visibility = Object.assign(new EventTarget(), { visibilityState: 'visible' }) as unknown as Document;
    const check = vi.fn(async () => {});
    const stop = scheduleAutoUpdateChecks(check, 15, target, visibility);

    await vi.advanceTimersByTimeAsync(0);
    await vi.advanceTimersByTimeAsync(60 * 60_000);
    target.dispatchEvent(new Event('focus'));
    target.dispatchEvent(new Event('online'));
    visibility.dispatchEvent(new Event('visibilitychange'));
    await vi.advanceTimersByTimeAsync(60 * 60_000);

    expect(check).not.toHaveBeenCalled();
    expect(() => stop()).not.toThrow();
  });
});
