// SPDX-License-Identifier: LGPL-2.1-or-later
// Strings in English and Chinese. Both are written here rather than fetched, so the
// bundle works with no network of any kind.

import type { ReactNode } from "react";
import { createContext, useContext, useMemo, useState } from "react";

export const languages = ["en", "zh"] as const;
export type Language = (typeof languages)[number];

const en = {
  "app.name": "GROMACS-RS Studio",
  "app.subtitle": "Reproducible molecular dynamics, visible while it runs",
  "nav.dashboard": "Dashboard",
  "nav.jobs": "Runs",
  "nav.submit": "New run",
  "nav.viewer": "Viewer",
  "nav.packs": "Workflows",
  "nav.analyses": "Analyses",
  "nav.compare": "Compare runs",
  "nav.workflows": "Workflow runs",
  "job.manifest": "Manifest",
  "job.again": "Run this again",
  "job.again.help":
    "Submits the same run input file, by its hash, with the same settings. If those bytes are not in this store, it says so rather than running something else.",
  "job.report": "Report",
  "compare.pick": "Which runs",
  "compare.go": "Compare",
  "compare.two": "Pick at least two.",
  "compare.facts": "What was different",
  "compare.marked": "A row marked with · is one where the runs disagree.",
  "compare.mean": "mean",
  "compare.drift": "drift",
  "compare.nothing": "These runs share no term that moved, so there is nothing to compare.",
  "analyses.ask": "What to measure",
  "analyses.job": "Run",
  "analyses.kind": "Analysis",
  "analyses.selection": "Atoms",
  "analyses.second": "Second group",
  "analyses.second.help": "the atoms around them; the same atoms when left empty",
  "analyses.axis": "Axis",
  "analyses.bins": "Bins",
  "analyses.cutoff": "Cut-off (nm)",
  "analyses.stride": "Take one frame in",
  "analyses.stride.help": "A long run is measured faster with a larger stride.",
  "analyses.measure": "Measure",
  "analyses.measuring": "Measuring…",
  "analyses.over": "Over {frames} frames and {atoms} atoms.",
  "analyses.notes": "What this number is, and what it is not",
  "analyses.csv": "Numbers (CSV)",
  "analyses.svg": "Chart (SVG)",
  "analyses.png": "Chart (PNG)",
  "nav.settings": "Settings",
  "connect.title": "Connect to a server",
  "connect.explain":
    "Studio talks to a gmx-control on this machine. Paste its token, which is in the file 'token' of its store, or start the server with --open.",
  "connect.token": "Token",
  "connect.submit": "Connect",
  "connect.unknown":
    "The program listening at this address did not prove that it knows the token, so the token was not sent. Check that gmx-control is running.",
  "connect.refused": "The token was refused.",
  "system.title": "This machine",
  "system.threads": "Threads",
  "system.simd": "Vector width",
  "system.engine": "Engine",
  "system.version": "Version",
  "system.running": "Runs at a time",
  "jobs.title": "Runs",
  "jobs.none": "No runs yet.",
  "jobs.name": "Name",
  "jobs.state": "State",
  "jobs.atoms": "Atoms",
  "jobs.steps": "Steps",
  "jobs.created": "Submitted",
  "jobs.speed": "ns/day",
  "job.cancel": "Stop",
  "job.checkpoint": "Checkpoint",
  "job.fork": "Branch",
  "job.outputs": "Files",
  "job.log": "Log",
  "job.energies": "Energies",
  "job.terms": "Terms",
  "job.waiting": "Waiting for the first energies.",
  "job.parent": "Branched from run {id}",
  "job.cancel.confirm": "Stop this run? It writes a checkpoint first and can be branched later.",
  "submit.title": "New run",
  "submit.file": "Run input file (.tpr)",
  "submit.drop": "Drop a .tpr here, or choose one",
  "submit.name": "Name",
  "submit.threads": "Threads",
  "submit.threads.all": "All of the machine",
  "submit.steps": "Steps",
  "submit.steps.file": "As in the file",
  "submit.start": "Start",
  "submit.uploading": "Sending the file…",
  "judgement.note":
    "A graphical interface lowers the friction of the command line and enforces mechanical checks. It does not supply scientific judgement: the force field, the box, the ensemble, the equilibration and the convergence remain yours.",
  "error.title": "Something failed",
  "error.retry": "Try again",
  "state.queued": "queued",
  "state.running": "running",
  "state.finished": "finished",
  "state.cancelled": "stopped",
  "state.failed": "failed",
  "state.interrupted": "interrupted",
  "theme.title": "Theme",
  "connect.forget": "Forget the token",
  "theme.light": "Light",
  "theme.dark": "Dark",
  "theme.system": "System",
  language: "Language",
  loading: "Loading…",
} as const;

export type MessageKey = keyof typeof en;

const zh: Record<MessageKey, string> = {
  "app.name": "GROMACS-RS Studio",
  "app.subtitle": "可复现的分子动力学，运行过程可见",
  "nav.dashboard": "总览",
  "nav.jobs": "任务",
  "nav.submit": "新建任务",
  "nav.viewer": "查看器",
  "nav.packs": "工作流",
  "nav.analyses": "分析",
  "nav.compare": "任务对比",
  "nav.workflows": "流程运行",
  "job.manifest": "运行清单",
  "job.again": "再运行一次",
  "job.again.help":
    "按哈希提交同一个运行输入文件，设置不变。若本存储没有这些字节，它会直言相告，而不会改跑别的。",
  "job.report": "报告",
  "compare.pick": "选择任务",
  "compare.go": "对比",
  "compare.two": "至少选择两个。",
  "compare.facts": "差异之处",
  "compare.marked": "带 · 的行表示两次运行不同。",
  "compare.mean": "平均值",
  "compare.drift": "漂移",
  "compare.nothing": "这些任务没有共同变化的项，无法对比。",
  "analyses.ask": "测量什么",
  "analyses.job": "任务",
  "analyses.kind": "分析",
  "analyses.selection": "原子",
  "analyses.second": "第二组",
  "analyses.second.help": "周围的原子；留空则用同一组",
  "analyses.axis": "坐标轴",
  "analyses.bins": "分箱数",
  "analyses.cutoff": "截断 (nm)",
  "analyses.stride": "每隔几帧取一帧",
  "analyses.stride.help": "长轨迹用较大的步长测量更快。",
  "analyses.measure": "测量",
  "analyses.measuring": "测量中…",
  "analyses.over": "基于 {frames} 帧、{atoms} 个原子。",
  "analyses.notes": "这个数字是什么，不是什么",
  "analyses.csv": "数据 (CSV)",
  "analyses.svg": "图表 (SVG)",
  "analyses.png": "图表 (PNG)",
  "nav.settings": "设置",
  "connect.title": "连接服务器",
  "connect.explain":
    "Studio 通过本机的 gmx-control 工作。请粘贴其令牌（位于存储目录的 token 文件中），或使用 --open 启动服务器。",
  "connect.token": "令牌",
  "connect.submit": "连接",
  "connect.unknown":
    "该地址上的程序未能证明它知道令牌，因此没有发送令牌。请确认 gmx-control 正在运行。",
  "connect.refused": "令牌被拒绝。",
  "system.title": "本机",
  "system.threads": "线程数",
  "system.simd": "向量宽度",
  "system.engine": "引擎",
  "system.version": "版本",
  "system.running": "同时运行数",
  "jobs.title": "任务",
  "jobs.none": "尚无任务。",
  "jobs.name": "名称",
  "jobs.state": "状态",
  "jobs.atoms": "原子数",
  "jobs.steps": "步数",
  "jobs.created": "提交时间",
  "jobs.speed": "ns/天",
  "job.cancel": "停止",
  "job.checkpoint": "检查点",
  "job.fork": "分支",
  "job.outputs": "文件",
  "job.log": "日志",
  "job.energies": "能量",
  "job.terms": "物理量",
  "job.waiting": "等待第一批能量数据。",
  "job.parent": "分支自任务 {id}",
  "job.cancel.confirm": "停止此任务？它会先写入检查点，之后仍可分支继续。",
  "submit.title": "新建任务",
  "submit.file": "运行输入文件 (.tpr)",
  "submit.drop": "将 .tpr 拖到此处，或选择文件",
  "submit.name": "名称",
  "submit.threads": "线程数",
  "submit.threads.all": "使用全部线程",
  "submit.steps": "步数",
  "submit.steps.file": "依照文件",
  "submit.start": "开始",
  "submit.uploading": "正在发送文件…",
  "judgement.note":
    "图形界面降低了命令行的使用门槛并执行机械性检查，但不能替代科学判断：力场、盒子、系综、平衡与收敛仍由您负责。",
  "error.title": "出现错误",
  "error.retry": "重试",
  "state.queued": "排队中",
  "state.running": "运行中",
  "state.finished": "已完成",
  "state.cancelled": "已停止",
  "state.failed": "失败",
  "state.interrupted": "已中断",
  "theme.title": "主题",
  "connect.forget": "忘记令牌",
  "theme.light": "浅色",
  "theme.dark": "深色",
  "theme.system": "跟随系统",
  language: "语言",
  loading: "加载中…",
};

/** The catalogues; exported so that a test can hold them to each other. */
export const catalogues: Record<Language, Record<MessageKey, string>> = { en, zh };

/** Looks a message up and puts `{name}` values into it. */
export function translate(
  language: Language,
  key: MessageKey,
  values?: Record<string, string | number>,
): string {
  const text = catalogues[language][key] ?? en[key] ?? key;
  if (!values) return text;
  return text.replace(/\{(\w+)\}/g, (whole, name: string) =>
    name in values ? String(values[name]) : whole,
  );
}

interface Translation {
  language: Language;
  setLanguage: (language: Language) => void;
  t: (key: MessageKey, values?: Record<string, string | number>) => string;
}

const Context = createContext<Translation | null>(null);

/** The language the browser asks for, if we have it. */
function preferred(): Language {
  if (typeof navigator === "undefined") return "en";
  return navigator.languages?.some((l) => l.toLowerCase().startsWith("zh")) ? "zh" : "en";
}

export function I18nProvider({
  children,
  language: given,
}: {
  children: ReactNode;
  language?: Language;
}) {
  const [language, setLanguage] = useState<Language>(given ?? preferred());
  const value = useMemo<Translation>(
    () => ({
      language,
      setLanguage,
      t: (key, values) => translate(language, key, values),
    }),
    [language],
  );
  return <Context.Provider value={value}>{children}</Context.Provider>;
}

export function useI18n(): Translation {
  const value = useContext(Context);
  if (!value) throw new Error("useI18n outside an I18nProvider");
  return value;
}
