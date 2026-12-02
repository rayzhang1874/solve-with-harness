#!/usr/bin/env python3
"""Read-only structural validation of a solve-with-harness run specification.

Does not call a model, launch a harness, inspect credentials, or write data.
All relative paths, including case input paths, are relative to the spec directory.
Preflight evidence presence is checked; its truth and provider behavior are not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlsplit


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def sha_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def numbered_lines(path):
    with path.open(encoding='utf-8') as stream:
        yield from enumerate(stream, 1)


def validate(spec, base, stage='plan'):
    errors, warnings, files = [], [], {}
    ready = stage == 'ready'
    base = Path(base).resolve()

    def missing(condition, message):
        if not condition:
            (errors if ready else warnings).append(message)

    def section(parent, key):
        value = parent.get(key, {})
        if not isinstance(value, dict):
            errors.append(f'{key} must be an object')
            return {}
        return value

    def file_reference(value, label):
        if not nonempty(value):
            errors.append(f'{label} must be a file path')
            return None
        try:
            path = (base / value).resolve()
        except (OSError, RuntimeError, ValueError):
            errors.append(f'{label}: invalid or unresolvable file path')
            return None
        if not path.is_file():
            errors.append(f'{label}: file not found')
            return None
        if str(path) not in files:
            files[str(path)] = sha_file(path)
        return path

    def evidence_paths(value, label):
        if not isinstance(value, list):
            errors.append(f'{label} must be a list of file paths')
            return
        missing(bool(value), f'{label}: attach relevant inspected evidence')
        for item in value:
            file_reference(item, label)

    if not isinstance(spec, dict):
        return {'errors': ['run spec must be an object'], 'warnings': [], 'read_only': True}

    task = section(spec, 'task')
    harness = section(spec, 'harness')
    resource = section(spec, 'resource')
    reasoning = section(spec, 'reasoning')
    execution = section(spec, 'execution')
    tools = section(spec, 'tools')
    preflight = section(spec, 'preflight')
    output = section(spec, 'output')

    missing(nonempty(task.get('goal')), 'task.goal: state the actual problem or objective')
    missing(nonempty(task.get('acceptance')), 'task.acceptance: state how the result can be checked')
    if task.get('kind') not in ('single', 'batch', 'candidates'):
        errors.append('task.kind must be single, batch, or candidates')
    missing(nonempty(harness.get('name')), 'harness.name: select the existing or preferred harness')
    missing(nonempty(harness.get('entrypoint')), 'harness.entrypoint: identify the actual execution entrypoint')
    missing(nonempty(harness.get('resolved_version')), 'harness.resolved_version: record the inspected version or explicitly mark it unreported')

    mode = resource.get('mode')
    if mode is None:
        missing(False, 'resource.mode: choose inherit or api before inference')
    elif mode not in ('inherit', 'api'):
        errors.append('resource.mode must be inherit or api')
    missing(nonempty(resource.get('provider')), 'resource.provider: record the resolved provider')
    missing(nonempty(resource.get('model')), 'resource.model: record the resolved model')
    if resource.get('billing_source') not in ('subscription', 'api', 'local', 'unknown'):
        errors.append('resource.billing_source must be subscription, api, local, or unknown')
    evidence_paths(resource.get('identity_evidence', []), 'resource.identity_evidence')

    api = section(resource, 'api')
    if mode == 'inherit' and any(api.get(k) for k in ('connection_ref', 'endpoint', 'credential_ref')):
        errors.append('inherit mode must not silently use a second API configuration; resolve the mode')
    if mode == 'api':
        missing(nonempty(api.get('connection_ref')) or nonempty(api.get('endpoint')),
                'resource.api: provide a selected connection/script/profile reference or endpoint')
        missing(nonempty(api.get('credential_ref')), 'resource.api.credential_ref: identify the selected credential source')
        if api.get('credential_ref') is not None:
            value = api['credential_ref']
            if not nonempty(value) or not value.startswith(('env:', 'keychain:', 'profile:', 'script:', 'none:')):
                errors.append('credential_ref must reference env/keychain/profile/script/none, not contain a secret value')
            else:
                namespace, _, target = value.partition(':')
                if not target.strip():
                    errors.append('credential_ref must identify a nonempty source')
                elif namespace == 'env' and not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', target):
                    errors.append('env credential_ref must identify an environment variable name')
    if api.get('endpoint') is not None and not isinstance(api['endpoint'], str):
        errors.append('resource.api.endpoint must be a string or null')
    elif nonempty(api.get('endpoint')):
        try:
            parsed = urlsplit(api['endpoint'])
        except ValueError:
            errors.append('resource.api.endpoint is not a valid URL')
        else:
            if parsed.username or parsed.password or parsed.query:
                errors.append('endpoint must not embed credentials or query parameters; put parameter mapping in the adapter')
    forbidden_keys = {'apikey', 'xapikey', 'appsecret', 'clientsecret', 'accesskey', 'secret',
                      'accesstoken', 'refreshtoken', 'bearertoken', 'apitoken', 'password',
                      'authorization', 'xauthorization', 'authorizationheader'}
    def check_secret_fields(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                normalized = re.sub(r'[^a-z0-9]', '', str(key).lower())
                if normalized in forbidden_keys and value:
                    errors.append('resource.api contains a raw credential field; use a reference')
                check_secret_fields(value)
        elif isinstance(obj, list):
            for value in obj:
                check_secret_fields(value)
    check_secret_fields(api)

    if not isinstance(reasoning.get('native'), bool):
        errors.append('reasoning.native must be a boolean')
    if not nonempty(reasoning.get('effort')):
        errors.append('reasoning.effort must be explicit')
    if reasoning.get('native') is not True or reasoning.get('effort') != 'xhigh':
        if not nonempty(reasoning.get('explicit_user_override')):
            errors.append('native reasoning + xhigh is this user\'s standing preference; another setting requires a recorded explicit user instruction')
        else:
            warnings.append('reasoning preference overridden: verify the recorded instruction and actual provider mapping')

    missing(nonempty(execution.get('work_dir')), 'execution.work_dir: choose the user-authorized working directory')
    for key in ('concurrency', 'timeout_seconds_per_case', 'max_model_calls_per_case', 'candidates_per_problem'):
        if type(execution.get(key)) is not int or execution[key] <= 0:
            errors.append(f'execution.{key} must be a positive integer')
    decision = section(execution, 'concurrency_decision')
    decision_source = decision.get('source')
    if decision_source not in (None, 'user', 'config', 'delegated', 'single_default'):
        errors.append('execution.concurrency_decision.source must be user, config, delegated, or single_default')
    needs_concurrency_choice = (
        task.get('kind') in ('batch', 'candidates')
        or (type(execution.get('concurrency')) is int and execution['concurrency'] > 1)
        or (type(execution.get('candidates_per_problem')) is int and execution['candidates_per_problem'] > 1)
    )
    has_concurrency_decision = decision_source in ('user', 'config', 'delegated') and nonempty(decision.get('instruction'))
    if needs_concurrency_choice:
        missing(has_concurrency_decision,
                'execution.concurrency_decision: ask once for session concurrency or explicit delegation; template defaults are not a user decision')
    elif decision_source in ('user', 'config', 'delegated'):
        missing(nonempty(decision.get('instruction')), 'execution.concurrency_decision.instruction: record the existing user decision')
    api_concurrency = execution.get('api_request_concurrency')
    if api_concurrency is not None and (type(api_concurrency) is not int or api_concurrency <= 0):
        errors.append('execution.api_request_concurrency must be null or a positive integer')
    for key in ('required', 'available'):
        if not isinstance(tools.get(key), list) or not all(nonempty(x) for x in tools[key]):
            errors.append(f'tools.{key} must be a list of names')
    if all(isinstance(tools.get(k), list) and all(isinstance(x, str) for x in tools[k]) for k in ('required', 'available')):
        missing(set(tools['required']) <= set(tools['available']), 'required tools have not all been made available')

    if preflight.get('status') not in ('pending', 'passed', 'failed'):
        errors.append('preflight.status must be pending, passed, or failed')
    missing(preflight.get('status') == 'passed', 'preflight: inspect a real run through the selected harness before marking passed')
    evidence_paths(preflight.get('evidence_files', []), 'preflight.evidence_files')
    if preflight.get('reasoning_history') not in ('unverified', 'native', 'visible_only', 'not_applicable'):
        errors.append('preflight.reasoning_history must be unverified, native, visible_only, or not_applicable')
    missing(preflight.get('reasoning_history') != 'unverified', 'preflight.reasoning_history: record the actual supported state mechanism')
    if preflight.get('reasoning_history') == 'visible_only':
        warnings.append('visible-only history: document the observed incompatibility and its effect; each call must still use the selected reasoning settings')

    writeback = section(output, 'writeback')
    if type(writeback.get('enabled')) is not bool:
        errors.append('output.writeback.enabled must be a boolean')
    if writeback.get('enabled'):
        for key in ('destination', 'authorization'):
            missing(nonempty(writeback.get(key)), f'output.writeback.{key}: record the exact target and existing task authorization')
        fields = writeback.get('fields')
        missing(nonempty(fields) or (isinstance(fields,list) and bool(fields) and all(nonempty(x) for x in fields)),
                'output.writeback.fields: identify the fields or ranges to update')

    case_count = 0
    source = task.get('inputs_file')
    if source is not None and not isinstance(source, str):
        errors.append('task.inputs_file must be a string path or null')
    if source:
        path = file_reference(source, 'task.inputs_file')
        if path:
            seen = set()
            for line_number, line in numbered_lines(path):
                if not line.strip():
                    continue
                try:
                    case = json.loads(line)
                except ValueError:
                    errors.append(f'inputs line {line_number}: invalid JSON')
                    continue
                if not isinstance(case, dict):
                    errors.append(f'inputs line {line_number}: case must be an object')
                    continue
                identifier = case.get('id')
                if not nonempty(identifier):
                    errors.append(f'inputs line {line_number}: missing stable id')
                elif identifier in seen:
                    errors.append(f'inputs line {line_number}: duplicate id')
                else:
                    seen.add(identifier)
                if not nonempty(case.get('prompt')):
                    errors.append(f'inputs line {line_number}: missing prompt')
                inputs = case.get('inputs', [])
                if not isinstance(inputs, list):
                    errors.append(f'inputs line {line_number}: inputs must be a list')
                else:
                    for item in inputs:
                        if not isinstance(item, dict) or not nonempty(item.get('type')):
                            errors.append(f'inputs line {line_number}: invalid input descriptor')
                        elif 'path' in item:
                            file_reference(item['path'], f'inputs line {line_number}')
                case_count += 1
            if not case_count:
                errors.append('task.inputs_file contains no cases')
    elif task.get('kind') == 'batch':
        missing(False, 'batch configuration needs normalized task.inputs_file, or use a purpose-built adapter instead of this optional validator')

    if case_count > 1 and not needs_concurrency_choice:
        missing(has_concurrency_decision,
                'execution.concurrency_decision: multiple input cases require a concurrency decision even when task.kind is single')

    fingerprint = None
    if not errors:
        payload = json.dumps({'spec': spec, 'case_count': case_count, 'file_hashes': files}, ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()
    warnings.append('Structural check only: evidence contents, credential validity, upstream capability and answer correctness are not verified by this script')
    return {'stage': stage, 'resource_mode': mode if mode in ('inherit','api') else None, 'case_count': case_count, 'errors': errors,
            'warnings': warnings, 'fingerprint': fingerprint, 'read_only': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path)
    parser.add_argument('--stage', choices=('plan', 'ready'), default='plan')
    args = parser.parse_args()
    path = args.spec.resolve()
    try:
        report = validate(json.loads(path.read_text(encoding='utf-8')), path.parent, args.stage)
    except (OSError, ValueError, TypeError) as exc:
        # Avoid echoing input contents, which could contain credentials.
        report = {'errors': [f'Unable to validate input: {type(exc).__name__}'], 'read_only': True}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 2 if report['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
