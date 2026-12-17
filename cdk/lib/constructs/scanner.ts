import * as cdk from 'aws-cdk-lib';
import * as agentcore from 'aws-cdk-lib/aws-bedrockagentcore';
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as logs from 'aws-cdk-lib/aws-logs';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as sfn from 'aws-cdk-lib/aws-stepfunctions';
import * as tasks from 'aws-cdk-lib/aws-stepfunctions-tasks';
import * as events from 'aws-cdk-lib/aws-events';
import * as targets from 'aws-cdk-lib/aws-events-targets';
import { Construct } from 'constructs';
import { NagSuppressions } from 'cdk-nag';
import * as path from 'path';
import { pythonBundle } from '../bundling';
import { ScanConfig, StackConfig, scanDefaults } from '../config';
import { userAgentEnvironment } from '../solution';
import { modelArns } from './agent';

export interface ScanConstructProps {
  inputBucket: s3.IBucket;
  outputBucket: s3.IBucket;
  scan: ScanConfig;
  /** Models classification may use; the same list the digitizer is allowed. */
  allowedModelIds: string[];
  /** When enabled, PrepareScan also accepts scans from the SDMA content bucket. */
  sdma: StackConfig['sdma'];
  heartbeatSeconds: number;
  vpcConfig?: { vpc: ec2.IVpc; vpcSubnets: ec2.SubnetSelection; securityGroups: ec2.ISecurityGroup[] };
}

/** Point cloud formats the upload trigger starts a run for (pidtwin.scan.cloud.SUFFIXES). */
const EXTENSIONS = ['las', 'laz', 'ply', 'e57'];

/**
 * The scan side: an AgentCore Runtime that segments one point cloud into a scene graph, classifies
 * its components with a Bedrock model and matches it against a plant graph, plus the two Lambdas
 * around it and the workflow that drives them.
 *
 * One scan is one session, unlike a drawing whose sheets each get their own: segmentation holds the
 * whole cloud in memory, so splitting it would mean splitting the plant.
 */
export class ScanConstruct extends Construct {
  public readonly runtime: agentcore.Runtime;
  public readonly stateMachine: sfn.StateMachine;

  constructor(scope: Construct, id: string, props: ScanConstructProps) {
    super(scope, id);
    const stack = cdk.Stack.of(this);
    const scanTimeout = cdk.Duration.minutes(props.scan.scanTimeoutMinutes);
    const sdmaBucket = props.sdma.enabled ? props.sdma.contentBucketName : undefined;
    const sourceBuckets = [props.inputBucket.bucketName, ...(sdmaBucket ? [sdmaBucket] : [])];

    // ---- agent runtime ----
    const bundle = pythonBundle({ sourceDir: path.join(__dirname, '..', '..', 'scanner'), includePidtwin: true });
    this.runtime = new agentcore.Runtime(this, 'Runtime', {
      runtimeName: `${stack.stackName.replace(/[^A-Za-z0-9]/g, '')}_scanner`.slice(0, 48),
      description: 'Segments one 3D scan into a scene graph, classifies it, and matches it to a plant graph',
      agentRuntimeArtifact: agentcore.AgentRuntimeArtifact.fromCodeAsset({
        path: bundle.path,
        ...bundle.options,
        runtime: agentcore.AgentCoreRuntime.PYTHON_3_13,
        entrypoint: ['main.py'],
      }),
      // V2: faster session starts and memory reclaimed through the session
      platformVersion: agentcore.PlatformVersion.V2,
      networkConfiguration: props.vpcConfig
        ? agentcore.RuntimeNetworkConfiguration.usingVpc(this, {
          vpc: props.vpcConfig.vpc,
          vpcSubnets: props.vpcConfig.vpcSubnets,
          securityGroups: props.vpcConfig.securityGroups,
        })
        : agentcore.RuntimeNetworkConfiguration.usingPublicNetwork(),
      lifecycleConfiguration: {
        idleRuntimeSessionTimeout: cdk.Duration.minutes(15),
        maxLifetime: cdk.Duration.minutes(Math.min(scanTimeout.toMinutes() + 15, 480)),
      },
      environmentVariables: {
        OUTPUT_BUCKET: props.outputBucket.bucketName,
        SOURCE_BUCKETS: JSON.stringify(sourceBuckets),
        ALLOWED_MODEL_IDS: JSON.stringify(props.allowedModelIds),
        MAX_SCAN_MB: String(props.scan.maxScanMb),
        MAX_SCAN_POINTS: String(props.scan.maxScanPoints),
        HEARTBEAT_SECONDS: String(props.heartbeatSeconds),
        // your own point segmentation model, if any (pidtwin.scan.model.AsyncEndpoint); requests and
        // responses pass through model-io/ in the output bucket
        SCAN_MODEL: JSON.stringify(props.scan.model.endpointName ? props.scan.model : {}),
        LOG_LEVEL: 'INFO',
        ...userAgentEnvironment(),
      },
    });
    if (props.scan.model.endpointName) {
      this.runtime.role.addToPrincipalPolicy(new iam.PolicyStatement({
        sid: 'InvokeSegmentationModel',
        actions: ['sagemaker:InvokeEndpointAsync'],
        // endpoint ARNs are lower case
        resources: [`arn:${stack.partition}:sagemaker:${stack.region}:${stack.account}:endpoint/${props.scan.model.endpointName.toLowerCase()}`],
      }));
    }
    props.outputBucket.grantReadWrite(this.runtime.role);
    props.inputBucket.grantRead(this.runtime.role);
    this.grantSdmaRead(this.runtime.role, props);
    this.runtime.role.addToPrincipalPolicy(new iam.PolicyStatement({
      sid: 'InvokeAllowedModels',
      actions: ['bedrock:InvokeModel', 'bedrock:InvokeModelWithResponseStream'],
      resources: [...new Set(props.allowedModelIds.flatMap((m) => modelArns(m, stack.region, stack.account)))],
    }));
    this.runtime.role.addToPrincipalPolicy(new iam.PolicyStatement({
      sid: 'StepFunctionsCallback',
      actions: ['states:SendTaskSuccess', 'states:SendTaskFailure', 'states:SendTaskHeartbeat'],
      resources: ['*'], // these actions do not support resource-level permissions
    }));
    NagSuppressions.addResourceSuppressions(this.runtime.role, [
      {
        id: 'AwsSolutions-IAM5',
        reason: 'Wildcards: AgentCore log groups and streams, X-Ray, CloudWatch metrics (namespace-conditioned), '
          + 'the input and output bucket objects, foundation models in every Region of a cross-Region inference '
          + 'profile, and Step Functions task callbacks, which have no resource-level permissions',
      },
    ], true);

    // ---- Lambdas ----
    const make = (name: string, dir: string, includePidtwin: boolean, extra: Partial<lambda.FunctionProps>) => {
      const b = pythonBundle({ sourceDir: path.join(__dirname, '..', '..', 'lambda', dir), includePidtwin });
      const fn = new lambda.Function(this, name, {
        runtime: lambda.Runtime.PYTHON_3_13,
        architecture: lambda.Architecture.ARM_64,
        code: lambda.Code.fromAsset(b.path, b.options),
        handler: 'index.lambda_handler',
        timeout: cdk.Duration.minutes(1),
        memorySize: 256,
        logGroup: new logs.LogGroup(this, `${name}Logs`, {
          retention: logs.RetentionDays.ONE_MONTH,
          removalPolicy: cdk.RemovalPolicy.DESTROY,
        }),
        ...(props.vpcConfig ?? {}),
        ...extra,
        environment: { LOG_LEVEL: 'INFO', ...userAgentEnvironment(), ...(extra.environment ?? {}) },
      });
      if (!props.vpcConfig) {
        NagSuppressions.addResourceSuppressions(fn, [{
          id: 'Prototype Security Nag Pack-LambdaInsideVPC',
          reason: 'VPC deployment is optional; set vpc.vpcId and vpc.subnetIds in config.json to enable it',
        }]);
      }
      return fn;
    };

    // pidtwin only for scan.cloud.SUFFIXES and the solution user agent: no numpy, so the bundle stays small
    const prepareScan = make('PrepareScan', 'prepare_scan', true, {
      description: 'Validates a scan, merges config, resolves the plant graph to match against',
      timeout: cdk.Duration.minutes(2),
      environment: {
        INPUT_BUCKET: props.inputBucket.bucketName,
        OUTPUT_BUCKET: props.outputBucket.bucketName,
        SOURCE_BUCKETS: JSON.stringify(sourceBuckets),
        DEFAULT_CONFIG: JSON.stringify(scanDefaults(props.scan)),
        ALLOWED_MODEL_IDS: JSON.stringify(props.allowedModelIds),
        MAX_SCAN_MB: String(props.scan.maxScanMb),
        SCAN_MODEL_ENDPOINT: props.scan.model.endpointName ?? '',
      },
    });
    props.inputBucket.grantRead(prepareScan);
    props.outputBucket.grantReadWrite(prepareScan); // also lists plant.graph.json for "latest"
    this.grantSdmaRead(prepareScan.role!, props);

    if (props.scan.model.endpointName) this.modelEndpointRole(props);

    const dispatchScan = make('DispatchScan', 'dispatch_scan', false, {
      description: 'Starts the AgentCore Runtime session for one scan and returns',
      environment: { AGENT_RUNTIME_ARN: this.runtime.agentRuntimeArn },
    });
    this.runtime.grantInvokeRuntime(dispatchScan);

    for (const fn of [prepareScan, dispatchScan]) {
      NagSuppressions.addResourceSuppressions(fn, [
        { id: 'AwsSolutions-IAM4', reason: 'AWS managed basic execution (and VPC access) policies for Lambda logging' },
        {
          id: 'AwsSolutions-IAM5',
          reason: 'CDK grant wildcards scoped to this stack: objects in its own buckets, their KMS keys, '
            + 'the agent runtime\'s endpoints (<runtime ARN>/*), and objects in the SDMA content bucket when enabled',
        },
      ], true);
    }

    // ---- workflow ----
    this.stateMachine = this.buildWorkflow(props, prepareScan, dispatchScan, scanTimeout);

    new cdk.CfnOutput(this, 'ScannerRuntimeArn', {
      value: this.runtime.agentRuntimeArn,
      description: 'AgentCore Runtime that segments and matches one scan per session',
    });
  }

  /**
   * The role your point segmentation model's endpoint runs as (pidtwin scan model deploy reads it from the
   * outputs): it reads model-io/ (its model archive and the scans' requests) and writes only its responses.
   */
  private modelEndpointRole(props: ScanConstructProps) {
    const stack = cdk.Stack.of(this);
    const role = new iam.Role(this, 'ModelEndpointRole', {
      assumedBy: new iam.ServicePrincipal('sagemaker.amazonaws.com'),
      description: `Runs the scan segmentation model endpoint ${props.scan.model.endpointName}`,
    });
    props.outputBucket.grantRead(role, 'model-io/*');
    props.outputBucket.grantPut(role, 'model-io/out/*');
    props.outputBucket.grantPut(role, 'model-io/failed/*');
    // the public Ray Serve image for SageMaker (AWS Deep Learning Containers), PyTorch inside
    role.addToPolicy(new iam.PolicyStatement({ actions: ['ecr:GetAuthorizationToken'], resources: ['*'] }));
    role.addToPolicy(new iam.PolicyStatement({
      actions: ['ecr:BatchGetImage', 'ecr:GetDownloadUrlForLayer', 'ecr:BatchCheckLayerAvailability'],
      resources: [`arn:${stack.partition}:ecr:${stack.region}:763104351884:repository/ray`],
    }));
    role.addToPolicy(new iam.PolicyStatement({
      actions: ['logs:CreateLogGroup', 'logs:CreateLogStream', 'logs:PutLogEvents', 'logs:DescribeLogStreams'],
      resources: [`arn:${stack.partition}:logs:${stack.region}:${stack.account}:log-group:/aws/sagemaker/Endpoints/*`],
    }));
    role.addToPolicy(new iam.PolicyStatement({
      actions: ['cloudwatch:PutMetricData'], resources: ['*'],
      conditions: { StringEquals: { 'cloudwatch:namespace': ['/aws/sagemaker/Endpoints', 'AWS/SageMaker'] } },
    }));
    NagSuppressions.addResourceSuppressions(role, [{
      id: 'AwsSolutions-IAM5',
      reason: 'model-io/ objects in the output bucket and its key (CDK grants); ecr:GetAuthorizationToken and '
        + 'cloudwatch:PutMetricData take no resource (the latter is limited by namespace); the endpoint\'s own log groups',
    }], true);
    new cdk.CfnOutput(stack, 'ScanModelRoleArn', {
      value: role.roleArn, description: 'Execution role for the scan segmentation model endpoint (pidtwin scan model deploy)',
    });
    new cdk.CfnOutput(stack, 'ScanModelIoUri', {
      value: `s3://${props.outputBucket.bucketName}/model-io/`,
      description: 'Where the scan model endpoint finds its archive and requests, and writes its responses',
    });
  }

  private grantSdmaRead(role: iam.IRole, props: ScanConstructProps) {
    if (!props.sdma.enabled) return;
    role.addToPrincipalPolicy(new iam.PolicyStatement({
      actions: ['s3:GetObject'],
      resources: [`arn:aws:s3:::${props.sdma.contentBucketName}/*`],
    }));
    if (props.sdma.contentBucketKmsKeyArn) {
      role.addToPrincipalPolicy(new iam.PolicyStatement({
        actions: ['kms:Decrypt'],
        resources: [props.sdma.contentBucketKmsKeyArn],
      }));
    }
  }

  /** PrepareScan -> DispatchScan (waits on the agent's task token). A failure writes <execution>/_FAILED.json. */
  private buildWorkflow(props: ScanConstructProps, prepareScan: lambda.IFunction, dispatchScan: lambda.IFunction,
    scanTimeout: cdk.Duration): sfn.StateMachine {
    const prepare = new tasks.LambdaInvoke(this, 'ValidateScan', {
      lambdaFunction: prepareScan,
      comment: 'Validate the scan, merge config, resolve the plant graph',
      payload: sfn.TaskInput.fromObject({
        'bucket.$': '$.bucket',
        'key.$': '$.key',
        'config.$': '$.config',
        'fileName.$': '$.fileName',
        executionName: sfn.JsonPath.stringAt('$$.Execution.Name'),
      }),
      payloadResponseOnly: true,
    });
    const defaults = new sfn.Pass(this, 'DefaultConfig', {
      // "" rather than null: CDK drops null-valued parameters, and PrepareInput/PrepareScan read
      // $.fileName (an empty name means "name the file by its key")
      parameters: { config: {}, fileName: '' },
      resultPath: '$.defaults',
    });
    const withConfig = new sfn.Pass(this, 'MergeInput', {
      parameters: { 'merged.$': 'States.JsonMerge($.defaults, $, false)' },
      outputPath: '$.merged',
    });

    const dispatch = new tasks.LambdaInvoke(this, 'ProcessScan', {
      lambdaFunction: dispatchScan,
      comment: 'Start the AgentCore session for the scan; wait for its SendTaskSuccess',
      integrationPattern: sfn.IntegrationPattern.WAIT_FOR_TASK_TOKEN,
      payload: sfn.TaskInput.fromObject({
        taskToken: sfn.JsonPath.taskToken,
        execution: sfn.JsonPath.stringAt('$$.Execution.Id'),
        retryCount: sfn.JsonPath.numberAt('$$.State.RetryCount'),
        'bucket.$': '$.bucket',
        'scan.$': '$.scan',
        'config.$': '$.config',
      }),
      heartbeatTimeout: sfn.Timeout.duration(cdk.Duration.seconds(props.heartbeatSeconds * 5)),
      taskTimeout: sfn.Timeout.duration(scanTimeout),
      resultPath: '$.result',
    });
    dispatch.addRetry({
      errors: [
        'States.HeartbeatTimeout', // the session died or hung
        'ThrottlingException', 'ModelThrottledException', 'ServiceUnavailableException',
        'ModelNotReadyException', 'ModelErrorException', 'InternalServerException',
      ],
      interval: cdk.Duration.minutes(1),
      backoffRate: 2,
      maxAttempts: 2,
    });

    const summarize = new tasks.CallAwsService(this, 'WriteSummary', {
      comment: 'Write <execution>/summary.json',
      service: 's3',
      action: 'putObject',
      parameters: {
        Bucket: props.outputBucket.bucketName,
        Key: sfn.JsonPath.format('{}/summary.json', sfn.JsonPath.stringAt('$$.Execution.Name')),
        // an object, not a string: the SDK integration serializes Body itself
        Body: sfn.JsonPath.objectAt('$.result'),
        ContentType: 'application/json',
      },
      iamResources: [props.outputBucket.arnForObjects('*')],
      resultPath: sfn.JsonPath.DISCARD,
    });

    const failureMessage = new sfn.Pass(this, 'FailureMessage', {
      parameters: {
        message: sfn.JsonPath.format('{}: {}', sfn.JsonPath.stringAt('$.error.Error'),
          sfn.JsonPath.stringAt('$.error.Cause')),
      },
      resultPath: '$.failure',
    });
    const recordFailure = new tasks.CallAwsService(this, 'RecordFailure', {
      comment: 'Write <execution>/_FAILED.json with the error',
      service: 's3',
      action: 'putObject',
      parameters: {
        Bucket: props.outputBucket.bucketName,
        Key: sfn.JsonPath.format('{}/_FAILED.json', sfn.JsonPath.stringAt('$$.Execution.Name')),
        // an object, not a string: the SDK integration serializes Body itself
        Body: sfn.JsonPath.objectAt('$.failure'),
        ContentType: 'application/json',
      },
      iamResources: [props.outputBucket.arnForObjects('*')],
      resultPath: sfn.JsonPath.DISCARD,
    });
    failureMessage.next(recordFailure)
      .next(new sfn.Fail(this, 'ScanFailed', { errorPath: '$.error.Error', causePath: '$.error.Cause' }));
    for (const task of [prepare, dispatch]) {
      task.addCatch(failureMessage, { errors: ['States.ALL'], resultPath: '$.error' });
    }

    // The upload rule matches on prefix only (EventBridge limits wildcard patterns); uploads with
    // other extensions end here. Manual starts always go on, so PrepareScan can report a bad key.
    const exts = EXTENSIONS.flatMap((e) => [e, e.toUpperCase()]);
    const supported = new sfn.Choice(this, 'SupportedFile?')
      .when(sfn.Condition.or(
        sfn.Condition.isNotPresent('$.trigger'),
        ...exts.map((e) => sfn.Condition.stringMatches('$.key', `*.${e}`)),
      ), defaults)
      .otherwise(new sfn.Succeed(this, 'IgnoredUpload', { comment: 'Uploaded file is not a point cloud' }));
    defaults.next(withConfig).next(prepare).next(dispatch).next(summarize)
      .next(new sfn.Succeed(this, 'Succeeded'));

    const logGroup = new logs.LogGroup(this, 'WorkflowLogs', {
      retention: logs.RetentionDays.ONE_MONTH,
      removalPolicy: cdk.RemovalPolicy.DESTROY,
    });
    const stateMachine = new sfn.StateMachine(this, 'StateMachine', {
      definitionBody: sfn.DefinitionBody.fromChainable(supported),
      timeout: cdk.Duration.hours(24),
      logs: { destination: logGroup, level: sfn.LogLevel.ALL },
      tracingEnabled: true,
    });
    props.outputBucket.grantPut(stateMachine);
    NagSuppressions.addResourceSuppressions(stateMachine, [
      {
        id: 'AwsSolutions-IAM5',
        reason: 'Lambda invoke on function versions (:*), X-Ray / log delivery, and summary.json / _FAILED.json '
          + 'objects in the output bucket',
      },
    ], true);

    if (props.scan.uploadTrigger.enabled) {
      const rule = new events.Rule(this, 'UploadTrigger', {
        description: 'Start the scan-matching workflow when a point cloud is uploaded to the input bucket',
        eventPattern: {
          source: ['aws.s3'],
          detailType: ['Object Created'],
          detail: {
            bucket: { name: [props.inputBucket.bucketName] },
            ...(props.scan.uploadTrigger.prefix
              ? { object: { key: [{ prefix: props.scan.uploadTrigger.prefix }] } }
              : {}),
          },
        },
      });
      rule.addTarget(new targets.SfnStateMachine(stateMachine, {
        input: events.RuleTargetInput.fromObject({
          bucket: events.EventField.fromPath('$.detail.bucket.name'),
          key: events.EventField.fromPath('$.detail.object.key'),
          trigger: 'upload',
        }),
      }));
    }

    new cdk.CfnOutput(this, 'ScanStateMachineArn', {
      value: stateMachine.stateMachineArn,
      description: 'Scan-matching workflow (start with {"bucket": ..., "key": ..., "config": {...}})',
    });
    return stateMachine;
  }
}
