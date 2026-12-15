"""The scan side of the CDK app (cdk/lib/constructs/scanner.ts): synthesized through the real
app, because what matters is what CloudFormation receives.

Needs the CDK dependencies: cd cdk && npm ci. Skipped when they are missing.

Run: python -m unittest discover tests
"""
import json
import re
import subprocess
import unittest
from pathlib import Path

from pidtwin import solution

CDK = solution.CONFIG_PATH.parent / "cdk"
TS_NODE = CDK / "node_modules" / ".bin" / "ts-node"
STACK = "PNIDDigitization"


def synth(scan_config):
    """Template of the digitization stack with cfg.scan replaced, as a dict of resources."""
    script = (
        "const cdk = require('aws-cdk-lib');"
        "const { Template } = require('aws-cdk-lib/assertions');"
        "const { loadConfig, validateConfig } = require('./lib/config');"
        "const { PNIDNetworkStack } = require('./lib/network-stack');"
        "const { PNIDDigitizationStack } = require('./lib/pnid-digitization-stack');"
        "const { stackDescription } = require('./lib/solution');"
        f"const over = {json.dumps(scan_config)};"
        "const config = loadConfig();"
        "config.scan = { ...config.scan, ...over };"
        "validateConfig(config);"
        "const app = new cdk.App();"
        "const env = { account: '111111111111', region: 'us-east-1' };"
        f"const net = new PNIDNetworkStack(app, '{STACK}-Network', config, {{ env,"
        " description: stackDescription('network', 'network') });"
        f"const stack = new PNIDDigitizationStack(app, '{STACK}', {{ env, config, networking: net.networking,"
        " description: stackDescription() });"
        "console.log(JSON.stringify(Template.fromStack(stack).toJSON()));"
    )
    # no shell, and an argument list of the repo's ts-node and a fixed script
    r = subprocess.run([str(TS_NODE), "-T", "-e", script], cwd=CDK, capture_output=True, text=True)  # nosec B603  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    if r.returncode != 0:
        raise AssertionError(r.stderr[-4000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def synth_sdma(scan_enabled, deadline=("", "")):
    """Template of the SDMA connector stack, with the scan side on or off, and the COPC connector's farm and queue."""
    script = (
        "const cdk = require('aws-cdk-lib');"
        "const { Template } = require('aws-cdk-lib/assertions');"
        "const { loadConfig, validateConfig } = require('./lib/config');"
        "const { PNIDNetworkStack } = require('./lib/network-stack');"
        "const { PNIDDigitizationStack } = require('./lib/pnid-digitization-stack');"
        "const { PNIDSdmaStack } = require('./lib/sdma-stack');"
        "const config = loadConfig();"
        f"config.scan = {{ ...config.scan, enabled: {json.dumps(scan_enabled)} }};"
        "config.sdma = { enabled: true, contentBucketName: 'sdma-content', contentBucketKmsKeyArn: '',"
        " trustedRoleArns: ['arn:aws:iam::111111111111:role/sdma-invoke'],"
        f" deadlineFarmId: {json.dumps(deadline[0])}, deadlineQueueId: {json.dumps(deadline[1])} }};"
        "validateConfig(config);"
        "const app = new cdk.App();"
        "const env = { account: '111111111111', region: 'us-east-1' };"
        f"const net = new PNIDNetworkStack(app, '{STACK}-Network', config, {{ env }});"
        f"const d = new PNIDDigitizationStack(app, '{STACK}', {{ env, config, networking: net.networking }});"
        f"const s = new PNIDSdmaStack(app, '{STACK}-Sdma', {{ env, config, networking: net.networking,"
        " stateMachine: d.stateMachine, scanStateMachine: d.scanStateMachine, outputBucket: d.outputBucket,"
        " runtime: d.runtime });"
        "console.log(JSON.stringify(Template.fromStack(s).toJSON()));"
    )
    # no shell, and an argument list of the repo's ts-node and a fixed script
    r = subprocess.run([str(TS_NODE), "-T", "-e", script], cwd=CDK, capture_output=True, text=True)  # nosec B603  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    if r.returncode != 0:
        raise AssertionError(r.stderr[-4000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


@unittest.skipUnless(TS_NODE.exists(), "needs cd cdk && npm ci")
class ScanConnector(unittest.TestCase):
    """The SDMA scan connector (cdk/sdma/scan.template.json): one bridge function, only with scan.enabled."""

    def bridges(self, template):
        return {k: v for k, v in template["Resources"].items()
                if k.startswith("SdmaStartScan") and v["Type"] == "AWS::Lambda::Function"}

    def test_scan_bridge_starts_the_scan_workflow_and_the_connector_role_may_invoke_it(self):
        on = synth_sdma(True)
        (bridge,) = self.bridges(on).values()
        env = bridge["Properties"]["Environment"]["Variables"]
        self.assertEqual(env["CONTENT_BUCKET"], "sdma-content")
        self.assertIn("Scan", json.dumps(env["STATE_MACHINE_ARN"]))  # the scan workflow, not the drawing one
        self.assertIn("SdmaStartScanFunctionArn", on["Outputs"])
        for name in ("scan", "pair"):
            placeholders = set(re.findall(r"\{\{(\w+)\}\}", (CDK / "sdma" / f"{name}.template.json").read_text()))
            self.assertLessEqual(placeholders - {"Region"}, set(on["Outputs"]), name)
        (pair,) = [v for k, v in on["Resources"].items()
                   if k.startswith("SdmaPair") and v["Type"] == "AWS::Lambda::Function"]
        self.assertEqual(pair["Properties"]["Environment"]["Variables"]["CONTENT_BUCKET"], "sdma-content")
        role_policies = [v for k, v in on["Resources"].items()
                         if k.startswith("ConnectorRole") and v["Type"] == "AWS::IAM::Policy"]
        self.assertIn("SdmaStartScan", json.dumps(role_policies))
        self.assertIn("SdmaPair", json.dumps(role_policies))

    def test_no_scan_bridge_without_the_scan_side(self):
        off = synth_sdma(False)
        self.assertEqual(self.bridges(off), {})
        self.assertNotIn("SdmaStartScanFunctionArn", off["Outputs"])
        self.assertNotIn("SdmaPairFunctionArn", off["Outputs"])

    def test_the_copc_connector_role_may_submit_to_the_configured_queue_only(self):
        role_policies = lambda t: json.dumps([v for k, v in t["Resources"].items()
                                              if k.startswith("ConnectorRole") and v["Type"] == "AWS::IAM::Policy"])
        on = synth_sdma(False, ("farm-1", "queue-1"))
        self.assertIn("deadline:CreateJob", role_policies(on))
        self.assertIn("farm/farm-1/queue/queue-1/job/*", role_policies(on))
        placeholders = set(re.findall(r"\{\{(\w+)\}\}", (CDK / "sdma" / "copc.template.json").read_text()))
        # the template asset is passed when rendering, not a stack output
        self.assertLessEqual(placeholders - {"CopcTemplateProjectId", "CopcTemplateAssetId"}, set(on["Outputs"]))
        off = synth_sdma(False)
        self.assertNotIn("deadline:", role_policies(off))
        self.assertNotIn("SdmaDeadlineQueueId", off["Outputs"])


@unittest.skipUnless(TS_NODE.exists(), "needs cd cdk && npm ci")
class ScanStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.off = synth({"enabled": False})
        cls.on = synth({"enabled": True})

    def scan_resources(self, template, kind=None):
        return {k: v for k, v in template["Resources"].items()
                if k.startswith("Scan") and (kind is None or v["Type"] == kind)}

    def test_nothing_is_deployed_when_disabled(self):
        self.assertEqual(self.scan_resources(self.off), {})
        self.assertEqual([k for k in self.off.get("Outputs", {}) if k.startswith("Scan")], [])

    def test_enabled_adds_a_runtime_two_lambdas_and_a_workflow(self):
        self.assertEqual(len(self.scan_resources(self.on, "AWS::BedrockAgentCore::Runtime")), 1)
        self.assertEqual(len(self.scan_resources(self.on, "AWS::Lambda::Function")), 2)
        self.assertEqual(len(self.scan_resources(self.on, "AWS::StepFunctions::StateMachine")), 1)
        # the digitizer is untouched: its own runtime and three Lambdas are still there
        runtimes = [v for v in self.on["Resources"].values() if v["Type"] == "AWS::BedrockAgentCore::Runtime"]
        self.assertEqual(len(runtimes), 2)

    def test_the_runtime_is_v2_and_carries_the_scan_limits(self):
        runtime = next(iter(self.scan_resources(self.on, "AWS::BedrockAgentCore::Runtime").values()))
        self.assertEqual(runtime["Properties"]["PlatformVersion"], "V2")
        env = runtime["Properties"]["EnvironmentVariables"]
        self.assertEqual(env["MAX_SCAN_POINTS"], "20000000")
        self.assertIn("MAX_SCAN_MB", env)

    def test_the_upload_trigger_watches_the_scan_prefix_only(self):
        rules = {k: v for k, v in self.on["Resources"].items() if v["Type"] == "AWS::Events::Rule"}
        prefixes = sorted(r["Properties"]["EventPattern"]["detail"]["object"]["key"][0]["prefix"]
                          for r in rules.values())
        self.assertEqual(prefixes, ["drawings/", "scans/"])

    def test_both_workflows_default_every_field_prepare_reads(self):
        """A manual start or an upload carries no fileName. CDK drops null-valued Pass parameters, so
        a null default vanishes and PrepareInput/PrepareScan fail on $.fileName (only SDMA runs, which
        always pass one, used to get through)."""
        machines = [v for v in self.on["Resources"].values() if v["Type"] == "AWS::StepFunctions::StateMachine"]
        self.assertEqual(len(machines), 2)
        for sm in machines:
            body = sm["Properties"]["DefinitionString"]
            text = "".join(p if isinstance(p, str) else "<ref>" for p in body["Fn::Join"][1]) \
                if isinstance(body, dict) else body
            states = json.loads(text.replace("<ref>", "x"))["States"]
            defaults = states["DefaultConfig"]["Parameters"]
            # payloadResponseOnly: the Lambda payload is the state's Parameters
            payload = next(s["Parameters"] for s in states.values() if "fileName.$" in s.get("Parameters", {}))
            needed = {k[:-2] for k, v in payload.items() if k.endswith(".$") and v.startswith("$.")} - {"bucket", "key"}
            self.assertLessEqual(needed, set(defaults), f"no default for {needed - set(defaults)}")

    def test_s3_bodies_are_objects_not_pre_encoded_strings(self):
        """The putObject SDK integration serializes Body; a States.JsonToString body is encoded twice
        (summary.json and _FAILED.json came out as a quoted JSON string)."""
        for sm in (v for v in self.on["Resources"].values() if v["Type"] == "AWS::StepFunctions::StateMachine"):
            body = json.dumps(sm["Properties"]["DefinitionString"])
            self.assertNotIn("States.JsonToString", body)

    def test_a_shared_upload_prefix_is_rejected(self):
        with self.assertRaises(AssertionError) as cm:
            synth({"enabled": True, "uploadTrigger": {"enabled": True, "prefix": "drawings/"}})
        self.assertIn("must differ from orchestration.uploadTrigger.prefix", str(cm.exception))

    def test_an_unlisted_classification_model_is_rejected(self):
        with self.assertRaises(AssertionError) as cm:
            synth({"enabled": True, "modelId": "us.example.unlisted-model"})
        self.assertIn("must be one of digitization.allowedModelIds", str(cm.exception))

    def test_a_segmentation_model_is_invoked_by_the_runtime_only(self):
        t = synth({"enabled": True, "model": {"endpointName": "Seg-Net", "voxel": 0.03, "timeoutMinutes": 60}})
        runtime = next(v for v in t["Resources"].values() if v["Type"] == "AWS::BedrockAgentCore::Runtime"
                       and "MAX_SCAN_POINTS" in v["Properties"]["EnvironmentVariables"])
        env = runtime["Properties"]["EnvironmentVariables"]
        self.assertEqual(json.loads(env["SCAN_MODEL"])["endpointName"], "Seg-Net")
        policies = json.dumps([v for v in t["Resources"].values() if v["Type"] == "AWS::IAM::Policy"])
        self.assertIn("sagemaker:InvokeEndpointAsync", policies)
        self.assertIn("endpoint/seg-net", policies)               # endpoint ARNs are lower case
        off = synth({"enabled": True, "items": None,       # explicit, whatever the local config.json sets
                     "model": {"endpointName": None, "voxel": 0.03, "timeoutMinutes": 60}})
        self.assertNotIn("sagemaker:InvokeEndpointAsync", json.dumps(off))

    def test_model_items_without_a_model_are_rejected(self):
        with self.assertRaises(AssertionError) as cm:
            synth({"enabled": True, "items": "model", "model": {"endpointName": None, "voxel": 0.03, "timeoutMinutes": 60}})
        self.assertIn("needs scan.model.endpointName", str(cm.exception))

    def test_photo_first_is_off_by_default_and_reaches_prepare_scan(self):
        fns = [v for v in self.scan_resources(self.on, "AWS::Lambda::Function").values()
               if "DEFAULT_CONFIG" in v["Properties"]["Environment"]["Variables"]]
        self.assertEqual(len(fns), 1)                                 # PrepareScan
        cfg = json.loads(fns[0]["Properties"]["Environment"]["Variables"]["DEFAULT_CONFIG"])
        pf = cfg["photoFirst"]
        self.assertEqual((pf["enabled"], pf["box"]), (False, None))
        self.assertLessEqual({"boxModelId", "tagSurvey", "surveyModelId", "surveyPanoramas", "photoCheck"}, set(pf))

    def test_an_unlisted_photo_first_model_is_rejected(self):
        with self.assertRaises(AssertionError) as cm:
            synth({"enabled": True, "photoFirst": {"enabled": True, "box": None, "boxModelId": "us.example.unlisted",
                                                   "tagSurvey": True, "surveyModelId": "us.openai.gpt-6.1-sol",
                                                   "surveyPanoramas": 15, "photoCheck": True}})
        self.assertIn("scan.photoFirst.boxModelId", str(cm.exception))

    def test_the_runtime_may_read_the_input_bucket_and_write_the_output_bucket(self):
        policies = [v for k, v in self.on["Resources"].items()
                    if k.startswith("ScanRuntime") and v["Type"] == "AWS::IAM::Policy"]
        actions = {a for p in policies for s in p["Properties"]["PolicyDocument"]["Statement"]
                   for a in (s["Action"] if isinstance(s["Action"], list) else [s["Action"]])}
        self.assertLessEqual({"s3:GetObject", "s3:PutObject", "bedrock:InvokeModel",
                              "states:SendTaskSuccess", "states:SendTaskHeartbeat"}, actions)


if __name__ == "__main__":
    unittest.main()
