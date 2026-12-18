import { invoke } from '@tauri-apps/api/core';
import { toast } from 'sonner';
import i18n from '@/i18n';
import { useAppStore } from '@/stores/appStore';
import type { DownloadStatus, InstallStatus, UpdateInfo } from '@/stores/types';
import { isTauri } from '@/utils/paths';
import { loggers } from '@/utils/logger';
import {
  dailyWindowReserved,
  explorationEnabled,
  explorationOwnsWindow,
  resumeExplorationAfterUpdate,
  suspendExplorationForUpdate,
} from './explorationService';
import { proxySettingsForUpdateDownload } from './proxyService';
import {
  checkAndPrepareDownload,
  clearPendingUpdateInfo,
  downloadUpdate,
  FallbackUpdateError,
  getUpdateSavePath,
  installUpdate,
  isActionableGitHubError,
  isDebugVersion,
  isExecutableInstaller,
  platformHasInstallableUpdate,
  restartApp,
  savePendingUpdateInfo,
  saveUpdateCompleteInfo,
} from './updateService';

let applying = false;
let downloadId = 0;
let autoTaskLaunchPending = false;

export const MANDATORY_AUTO_UPDATE_INTERVAL_MINUTES = 30;

export interface UpdateBlockers {
  /** A queued run is about to start; starting now would race the restart. */
  autoTaskLaunchPending: boolean;
  /** User task queue, daily run or a manual instance is working. */
  runningTasks: boolean;
  dailyWindow: boolean;
  /** Resident assist helpers are driving the game window. */
  assist: boolean;
}

export function updateBlockers(): UpdateBlockers {
  const state = useAppStore.getState();
  return {
    autoTaskLaunchPending,
    runningTasks: state.instances.some(instance => instance.isRunning),
    dailyWindow: dailyWindowReserved(),
    assist: explorationOwnsWindow(),
  };
}

/**
 * The resident assist never finishes on its own, so waiting for it to go idle waits
 * forever. It is the one busy source we may pre-empt: the updater restarts the app
 * anyway, and the persist preference re-arms the assist after the restart.
 */
export function assistIsOnlyBlocker(blockers: UpdateBlockers): boolean {
  return blockers.assist
    && !blockers.autoTaskLaunchPending
    && !blockers.runningTasks
    && !blockers.dailyWindow;
}

export function isAppBusyForUpdate(): boolean {
  const blockers = updateBlockers();
  return blockers.autoTaskLaunchPending
    || blockers.runningTasks
    || blockers.dailyWindow
    || blockers.assist;
}

export function setAutoTaskLaunchPending(pending: boolean): void {
  // 自动更新已移除，状态变更不再触发后台自动安装
  autoTaskLaunchPending = pending;
}

export function hasActionableUpdateAttention(updateInfo?: UpdateInfo | null): boolean {
  // Linux 没有可安装的更新包（GitHub 无 linux 资产、Mirror酱对 os=linux 返回 8001），
  // “检查不到下载链接 / 该平台无资源”在这个平台是**常态**而不是需要用户处理的异常。
  // 否则每次自动检查都会在状态栏亮一个黄标，把用户引向一个并不存在的修复动作。
  // 其余（GitHub 限流、Token 无效）仍然可操作，照常提示。
  if (!platformHasInstallableUpdate()) {
    return Boolean(isActionableGitHubError(updateInfo?.githubError));
  }
  return Boolean(
    updateInfo?.errorCode
    || isActionableGitHubError(updateInfo?.githubError)
    || (updateInfo?.hasUpdate && !updateInfo.downloadUrl),
  );
}

export function updateStatusTranslationKey(
  installStatus: InstallStatus,
  downloadStatus: DownloadStatus,
  updateInfo: UpdateInfo | null,
): string {
  if (installStatus === 'installing') return 'silentUpdate.applying';
  if (installStatus === 'completed') return 'silentUpdate.installComplete';
  if (installStatus === 'failed') return 'silentUpdate.installFailed';
  if (downloadStatus === 'completed') return 'silentUpdate.ready';
  if (downloadStatus === 'downloading') return 'silentUpdate.downloading';
  if (downloadStatus === 'failed') return 'mirrorChyan.downloadFailed';
  if (hasActionableUpdateAttention(updateInfo)) {
    return 'silentUpdate.attention';
  }
  return 'silentUpdate.listening';
}

/** One transport/controller shared by startup, the title bar and settings. */
export async function startUpdateDownload(info: UpdateInfo | null = useAppStore.getState().updateInfo): Promise<void> {
  const state = useAppStore.getState();
  if (
    !isTauri()
    || !platformHasInstallableUpdate()
    || !info?.downloadUrl
    || state.downloadStatus === 'downloading'
    || state.downloadStatus === 'completed'
    || ['installing', 'completed'].includes(state.installStatus)
  ) {
    return;
  }
  state.setInstallFallbackDir(null);
  const id = ++downloadId;
  state.setInstallError(null);
  state.setInstallStatus('idle');
  state.setDownloadError(null);
  state.setDownloadStatus('downloading');
  state.setDownloadProgress({ downloadedSize: 0, totalSize: info.fileSize || 0, speed: 0, progress: 0 });
  try {
    const savePath = await getUpdateSavePath(info.filename);
    if (id !== downloadId || useAppStore.getState().downloadStatus !== 'downloading') {
      return;
    }
    state.setDownloadSavePath(savePath);
    const result = await downloadUpdate({ url: info.downloadUrl, savePath, totalSize: info.fileSize,
      sha256: info.sha256, proxySettings: proxySettingsForUpdateDownload(info.downloadSource, state.proxySettings),
      onProgress: progress => useAppStore.getState().setDownloadProgress(progress) });
    if (id !== downloadId || useAppStore.getState().downloadStatus !== 'downloading') {
      return;
    }
    if (!result.success) {
      state.setDownloadError(result.error || null);
      state.setDownloadStatus(useAppStore.getState().downloadStatus === 'idle' ? 'idle' : 'failed');
      return;
    }
    state.setDownloadSavePath(result.actualSavePath);
    savePendingUpdateInfo({ versionName: info.versionName, releaseNote: info.releaseNote, channel: info.channel,
      downloadSavePath: result.actualSavePath, fileSize: info.fileSize, updateType: info.updateType,
      downloadSource: info.downloadSource, fullPackage: info.fullPackage, timestamp: Date.now() });
    // 下载完成后仅标记就绪，等待用户手动触发安装
    state.setDownloadStatus('completed');
  } catch (error) {
    if (id !== downloadId || useAppStore.getState().downloadStatus !== 'downloading') {
      return;
    }
    state.setDownloadError(error instanceof Error ? error.message : String(error));
    state.setDownloadStatus('failed');
  }
}

/** 仅在手动强制检查（force=true）时执行版本检查，绝不自动后台检查或自动开始下载。 */
export async function checkForSilentUpdate(force = false): Promise<void> {
  if (!force) {
    return;
  }
  const state = useAppStore.getState(), project = state.projectInterface;
  if (
    !isTauri()
    || import.meta.env.DEV
    || isDebugVersion(project?.version)
    || !project?.version
    || !(project.github || project.mirrorchyan_rid)
    || state.updateCheckLoading
    || ['downloading', 'completed'].includes(state.downloadStatus)
    || ['installing', 'completed'].includes(state.installStatus)
  ) {
    return;
  }
  const channel = state.mirrorChyanSettings.channel;
  state.setUpdateCheckLoading(true);
  try {
    const result = await checkAndPrepareDownload({
      resourceId: project.mirrorchyan_rid || '',
      currentVersion: project.version,
      channel,
      userAgent: 'MaaPetit',
      githubUrl: project.github,
      proxyUrl: state.proxySettings?.url,
      projectName: project.name,
    });
    const current = useAppStore.getState();
    if (
      !result
      || current.mirrorChyanSettings.channel !== channel
      || ['downloading', 'completed'].includes(current.downloadStatus)
      || applying
    ) {
      return;
    }
    current.setUpdateInfo(result);
    if (!platformHasInstallableUpdate()) {
      // Linux / macOS：仅检查并展示上游版本信息，不自动触发后台下载或弹窗安装
      // （见 updateService.platformHasInstallableUpdate）。
      loggers.app.info('当前平台仅检查版本不自动安装，已记录上游版本信息');
    }
  } catch { /* 检查失败在设置页展示，不弹未请求的提示框 */ }
  finally {
    state.setUpdateCheckLoading(false);
  }
}

/** 用户手动触发的立即检查更新（仅比对版本，不自动下载或安装）。 */
export function checkForUpdateNow(): Promise<void> {
  return checkForSilentUpdate(true);
}

/** 自动安装已移除，保留兼容导出但始终返回 false。 */
export function tryAutoInstallUpdate(): Promise<boolean> {
  return Promise.resolve(false);
}

export async function applyUpdateAndRestart(
  options: { automatic?: boolean } = {},
): Promise<boolean> {
  // 自动更新已移除，拒绝任何自动安装调用，仅响应用户手动点击安装
  if (options.automatic) {
    return false;
  }
  const state = useAppStore.getState();
  const allowedInstallStates: InstallStatus[] = ['idle', 'failed'];
  if (
    applying
    || !isTauri()
    || state.downloadStatus !== 'completed'
    || !allowedInstallStates.includes(state.installStatus)
    || !state.updateInfo
    || !state.downloadSavePath
    || !state.basePath
  ) {
    return false;
  }
  let suspendedAssist = false;
  let reserved = false;
  // 在任何 await 前占用安装锁，防止并发或重复触发安装流程
  applying = true;
  try {
    const blockers = updateBlockers();
    if (
      blockers.autoTaskLaunchPending
      || blockers.runningTasks
      || blockers.dailyWindow
    ) {
      // 任务运行期间拒绝打断，提示用户等待结束后再手动安装
      toast.warning(i18n.t('silentUpdate.busy'));
      return false;
    }
    // 常驻辅助不会自行结束，手动安装时允许先暂停常驻辅助并在失败时恢复
    if (blockers.assist || explorationEnabled()) {
      try {
        suspendedAssist = await suspendExplorationForUpdate();
      } catch (error) {
        loggers.app.warn('更新前暂停常驻辅助失败:', error);
        return false;
      }
      if (isAppBusyForUpdate()) {
        if (suspendedAssist) resumeExplorationAfterUpdate();
        toast.warning(i18n.t('silentUpdate.busy'));
        return false;
      }
    }
    // 刚暂停任务时可能需短暂等待后端释放运行锁
    const attempts = suspendedAssist ? 3 : 1;
    for (let attempt = 0; attempt < attempts && !reserved; attempt += 1) {
      reserved = await invoke<boolean>('begin_update_install');
      if (!reserved && attempt < attempts - 1) {
        await new Promise(resolve => setTimeout(resolve, 400));
      }
    }
    if (!reserved) {
      if (suspendedAssist) resumeExplorationAfterUpdate();
      toast.warning(i18n.t('silentUpdate.busy'));
      return false;
    }
    state.setInstallError(null);
    state.setInstallStatus('installing');
    state.setShowUpdateDialog(false);
    state.setInstallFallbackDir(null);
    const info = state.updateInfo;
    const success = await installUpdate({
      zipPath: state.downloadSavePath,
      targetDir: state.basePath,
      newVersion: info.versionName,
      projectName: state.projectInterface?.name,
      fullPackage: info.fullPackage,
      updateType: info.updateType,
    });
    if (!success) throw new Error(i18n.t('mirrorChyan.installFailed'));
    const external = isExecutableInstaller(state.downloadSavePath);
    saveUpdateCompleteInfo({
      previousVersion: state.projectInterface?.version || '',
      newVersion: info.versionName,
      releaseNote: info.releaseNote,
      channel: info.channel,
      timestamp: Date.now(),
      requireVersionCheck: external,
    });
    clearPendingUpdateInfo();
    state.setInstallStatus('completed');
    if (external) {
      toast.info(i18n.t('mirrorChyan.installerOpened'));
      state.resetDownloadState();
      state.setInstallStatus('idle');
      // An external installer takes over without restarting us, so the assist comes back.
      if (suspendedAssist) resumeExplorationAfterUpdate();
    } else {
      await restartApp({ afterUpdate: true });
    }
    return true;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    state.setInstallError(message);
    state.setInstallStatus('failed');
    toast.error(message);
    state.setInstallFallbackDir(error instanceof FallbackUpdateError ? error.fallbackDir : null);
    // The install did not reach the restart, so hand the window back to the assist.
    if (suspendedAssist) resumeExplorationAfterUpdate();
    return false;
  } finally {
    if (reserved) await invoke('end_update_install').catch(() => {});
    applying = false;
  }
}

/** 后台定时与窗口唤醒自动检查已移除，保留空实现以兼容调用签名。 */
export function scheduleAutoUpdateChecks(
  _check: () => Promise<void>,
  _minutes: number = MANDATORY_AUTO_UPDATE_INTERVAL_MINUTES,
  _target: Window = window,
  _visibility: Document = document,
  _clock = () => Date.now(),
): () => void {
  return () => {};
}
