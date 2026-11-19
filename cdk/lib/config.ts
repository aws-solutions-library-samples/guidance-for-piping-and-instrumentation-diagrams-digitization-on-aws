import * as fs from 'fs';
import * as path from 'path';
import { EndpointFlags } from './constructs/networking';

/** Per-execution digitizer settings; a StartExecution input can override any of them under "config". */
export interface DigitizationConfig {
  modelId: string;
  allowedModelIds: string[];
  /** "tiled": tiled detect then trace; "single": one call on the whole sheet. */
  detect: 'tiled' | 'single';
  /** modelId: run the review on another allowed model; null = same as modelId. */
  review: { enabled: boolean; maxViews: number; modelId: string | null };
  dashedAsPiping: boolean;
  pdf: { dpi: number; maxPages: number };
}

/** The scan side (docs/SCAN_MATCHING.md); enabled: false deploys none of it. */
export interface ScanConfig {
  enabled: boolean;
  /** Bedrock model that classifies segmented components; null/classify false = geometry only. */
  modelId: string;
  classify: boolean;
  /** Working resolution of segmentation, in metres. */
  voxel: number;
  /** Parallel classification calls per scan. */
  workers: number;
  /**
   * Which plant graph a scan is matched against: an s3:// URI, a digitization execution name,
   * "latest" (the most recent plant.graph.json in the output bucket), or null for no matching.
   */
  plantGraph: string | null;
  /** Largest scan accepted, in MiB (a cheap check before the session starts). */
  maxScanMb: number;
  /**
   * Largest scan accepted, in points after thinning to the working voxel; files with more than 4x as
   * many raw points are refused before thinning. 17.6M working points peaked at 3.6 GiB on a real scan,
   * inside the AgentCore session's 8 GB.
   */
  maxScanPoints: number;
  scanTimeoutMinutes: number;
  uploadTrigger: { enabled: boolean; prefix: string };
  /**
   * Photo-first scene graphs (pidtwin.scan.photofirst): for an E57 scan exported with its
   * panoramas, items and tags come from the photos and the pipes from the points. One area per
   * execution, so the box is normally set per run (config.photoFirst.box in the execution input).
   */
  photoFirst: PhotoFirstConfig;
}

export interface PhotoFirstConfig {
  enabled: boolean;
  /** [xmin, ymin, zmin, xmax, ymax, zmax] in the scan's site metres; null = set per execution. */
  box: number[] | null;
  /** Vision model that boxes valves, gauges, instruments, pumps and vessels in the photos. */
  boxModelId: string;
  /** Read tag plates from the photos, place them in 3D and attach them to items. */
  tagSurvey: boolean;
  surveyModelId: string;
  /** Panoramas the tag survey reads, spread over the area. */
  surveyPanoramas: number;
  /** Ask the box model which item a sign labels when distance leaves it open. */
  photoCheck: boolean;
}

export interface StackConfig {
  /** Empty vpcId: the stack creates its own isolated VPC. Otherwise the existing VPC and subnets are used. */
  vpc: {
    vpcId: string;
    cidr: string;
    availabilityZoneIds: string[];
    subnetIds: string[];
    routeTableIds?: string[];
    createVpcEndpoints: boolean;
  };
  endpoints: EndpointFlags;
  digitization: DigitizationConfig;
  scan: ScanConfig;
  orchestration: {
    maxConcurrentSheets: number;
    sheetTimeoutMinutes: number;
    uploadTrigger: { enabled: boolean; prefix: string };
  };
  /** Connector for Spatial Data Management on AWS (docs/SDMA_CONNECTOR.md). */
  sdma: {
    enabled: boolean;
    /** SDMA content bucket the workflow reads drawings from. */
    contentBucketName: string;
    /** KMS key of the content bucket, if it uses SSE-KMS; empty otherwise. */
    contentBucketKmsKeyArn: string;
    /**
     * Execution roles of SDMA's ConnectorInvocationFunction, ConnectorInvocationAsyncFunction (they run the
     * connector) and ResourceOperationFunction (it test-assumes the role when the connector is created).
     */
    trustedRoleArns: string[];
  };
}

const DEFAULTS: StackConfig = JSON.parse(
  fs.readFileSync(path.join(__dirname, '..', 'config.json.template'), 'utf8'),
);

function merge<T>(base: T, over: any): T {
  if (over === undefined || over === null || typeof over !== 'object' || Array.isArray(over)) {
    return over === undefined ? base : over;
  }
  const out: any = { ...base };
  for (const [k, v] of Object.entries(over)) {
    out[k] = merge((base as any)?.[k], v);
  }
  return out;
}

/** Checks a config and returns it, so a bad config fails at synth rather than at deploy. */
export function validateConfig(cfg: StackConfig): StackConfig {
  const d = cfg.digitization;
  if (!d.allowedModelIds.includes(d.modelId)) {
    throw new Error(`digitization.modelId ${d.modelId} must be one of digitization.allowedModelIds`);
  }
  if (d.review.modelId != null && !d.allowedModelIds.includes(d.review.modelId)) {
    throw new Error(`digitization.review.modelId ${d.review.modelId} must be null or one of digitization.allowedModelIds`);
  }
  if (cfg.orchestration.sheetTimeoutMinutes < 5 || cfg.orchestration.sheetTimeoutMinutes > 465) {
    throw new Error('orchestration.sheetTimeoutMinutes must be between 5 and 465 (AgentCore sessions last at most 8 hours)');
  }
  const s = cfg.scan;
  if (s.enabled) {
    if (s.classify && !d.allowedModelIds.includes(s.modelId)) {
      throw new Error(`scan.modelId ${s.modelId} must be one of digitization.allowedModelIds`);
    }
    if (s.voxel < 0.002 || s.voxel > 0.2) {
      throw new Error('scan.voxel must be between 0.002 and 0.2 metres');
    }
    if (s.maxScanPoints < 1e5 || s.maxScanPoints > 1e9) {
      throw new Error('scan.maxScanPoints must be between 100,000 and 1,000,000,000');
    }
    if (s.scanTimeoutMinutes < 5 || s.scanTimeoutMinutes > 465) {
      throw new Error('scan.scanTimeoutMinutes must be between 5 and 465 (AgentCore sessions last at most 8 hours)');
    }
    const pf = s.photoFirst;
    if (pf.enabled) {
      for (const [k, id] of [['boxModelId', pf.boxModelId], ['surveyModelId', pf.surveyModelId]]) {
        if (!d.allowedModelIds.includes(id)) {
          throw new Error(`scan.photoFirst.${k} ${id} must be one of digitization.allowedModelIds`);
        }
      }
      if (pf.box !== null && (pf.box.length !== 6 || [0, 1, 2].some((i) => pf.box![i + 3] <= pf.box![i]))) {
        throw new Error('scan.photoFirst.box must be null or [xmin, ymin, zmin, xmax, ymax, zmax], each max above its min');
      }
      if (!Number.isInteger(pf.surveyPanoramas) || pf.surveyPanoramas < 1 || pf.surveyPanoramas > 100) {
        throw new Error('scan.photoFirst.surveyPanoramas must be an integer from 1 to 100');
      }
    }
    if (s.uploadTrigger.enabled && cfg.orchestration.uploadTrigger.enabled
        && s.uploadTrigger.prefix === cfg.orchestration.uploadTrigger.prefix) {
      throw new Error('scan.uploadTrigger.prefix must differ from orchestration.uploadTrigger.prefix, '
        + 'or one upload would start both workflows');
    }
  }
  if (cfg.sdma.enabled && (!cfg.sdma.contentBucketName || !cfg.sdma.trustedRoleArns.length)) {
    throw new Error('sdma.enabled needs sdma.contentBucketName and sdma.trustedRoleArns (see docs/SDMA_CONNECTOR.md)');
  }
  return cfg;
}

/** cdk/config.json over the defaults in config.json.template; config.json is optional. */
export function loadConfig(): StackConfig {
  const file = path.join(__dirname, '..', 'config.json');
  const user = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : {};
  return validateConfig(merge(DEFAULTS, user));
}

/** The per-execution part of the scan config, as the PrepareScan Lambda receives it. */
export function scanDefaults(
  s: ScanConfig,
): Pick<ScanConfig, 'modelId' | 'classify' | 'voxel' | 'workers' | 'plantGraph' | 'photoFirst'> {
  const { modelId, classify, voxel, workers, plantGraph, photoFirst } = s;
  return { modelId, classify, voxel, workers, plantGraph, photoFirst };
}

/** The per-execution part of the config, as the PrepareInput Lambda receives it. */
export function digitizationDefaults(d: DigitizationConfig): Omit<DigitizationConfig, 'allowedModelIds'> {
  const { allowedModelIds, ...rest } = d;
  return rest;
}
