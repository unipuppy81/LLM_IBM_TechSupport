import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, call

import local_deploy as d


def config():
    mounts = [{'type': 'bind', 'target': t, 'read_only': True} for t in
              ('/app/IBMTechSupport/models', '/app/IBMTechSupport/data', '/assets/hf-hub')]
    mounts.append({'type': 'volume', 'source': 'agent_logs', 'target': '/var/log/ibm-agent'})
    return {'services': {'agent': {'image': d.IMAGE, 'restart': 'on-failure:3',
            'ports': [{'host_ip': '127.0.0.1', 'target': 8000, 'published': '8000', 'protocol': 'tcp'}],
            'environment': {'AGENT_OPTIMIZE_READS': '0', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'},
            'volumes': mounts}}, 'volumes': {'agent_logs': {'name': d.VOLUME}}}


def item(state='running', health='healthy'):
    return {'Config': {'Image': d.IMAGE, 'Labels': {'com.docker.compose.project': d.PROJECT_NAME,
            'com.docker.compose.service': 'agent', 'com.docker.compose.project.working_dir': str(d.HERE)}},
            'State': {'Status': state, 'Running': state == 'running', 'Health': {'Status': health}},
            'NetworkSettings': {'Ports': {'8000/tcp': [{'HostIp': '127.0.0.1', 'HostPort': '8000'}]}}}


class LocalDeploymentTests(unittest.TestCase):
    def test_machine_local_paths_and_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ('models', 'data', 'cache'):
                (base / name).mkdir()
            with patch.object(d, 'PROJECT', base):
                env = d.local_environment({'AGENT_HF_CACHE': 'cache', 'AGENT_HOST_PORT': '8001',
                                           'AGENT_TORCH_INDEX': 'stale'})
                self.assertEqual(env['AGENT_MODELS_DIR'], str(base / 'models'))
                self.assertEqual(env['AGENT_DATA_DIR'], str(base / 'data'))
                self.assertEqual(env['AGENT_HF_CACHE'], str(base / 'cache'))
                self.assertEqual(env['AGENT_HOST_PORT'], '8001')
                self.assertNotIn('AGENT_TORCH_INDEX', env)
                with self.assertRaises(d.DeploymentError):
                    d.local_environment({'AGENT_HF_CACHE': 'missing'})
                with self.assertRaises(d.DeploymentError):
                    d.local_environment({'AGENT_HF_CACHE': 'cache', 'AGENT_HOST_PORT': '65536'})

    def test_local_config(self):
        d.validate_config(config(), {'AGENT_HOST_PORT': '8000'})

    def test_reject_unsafe_config(self):
        changes = [lambda a: a['ports'][0].update(host_ip='0.0.0.0'),
                   lambda a: a['volumes'][0].update(read_only=False),
                   lambda a: a['environment'].update(AGENT_OPTIMIZE_READS='1'),
                   lambda a: a.update(restart='always'), lambda a: a.update(privileged=True)]
        for change in changes:
            c = config(); change(c['services']['agent'])
            with self.assertRaises(d.DeploymentError):
                d.validate_config(c, {'AGENT_HOST_PORT': '8000'})

    @patch.object(d, 'docker')
    def test_container_ownership(self, docker):
        other = item(); other['Config']['Labels']['com.docker.compose.service'] = 'other'
        docker.side_effect = [d.CONTAINER, json.dumps([other])]
        with self.assertRaises(d.DeploymentError):
            d.inspect_container()

    @patch.object(d, 'docker')
    def test_other_checkout_rejected(self, docker):
        other = item(); other['Config']['Labels']['com.docker.compose.project.working_dir'] = str(d.HERE / 'other')
        docker.side_effect = [d.CONTAINER, json.dumps([other])]
        with self.assertRaises(d.DeploymentError):
            d.inspect_container()

    @patch.object(d, 'wait_ready')
    @patch.object(d, 'compose')
    @patch.object(d, 'run')
    @patch.object(d, 'local_environment')
    @patch.object(d, 'inspect_container', return_value=None)
    @patch.object(d, 'docker', return_value='linux')
    def test_start_sequence(self, docker, inspect, env, run, compose, wait):
        env.return_value = {'AGENT_HOST_PORT': '8000'}
        compose.side_effect = [json.dumps(config()), None, None, None]
        d.start(360)
        self.assertEqual(compose.call_args_list, [
            call('config', '--format', 'json', env=env.return_value, capture=True),
            call('build', env=env.return_value),
            call('run', '--rm', '--no-deps', 'agent', 'python', '/opt/deployment/preflight.py', env=env.return_value),
            call('up', '-d', '--no-build', 'agent', env=env.return_value)])
        wait.assert_called_once_with(360)
        run.assert_called_once()

    @patch.object(d, 'wait_ready')
    @patch.object(d, 'compose')
    @patch.object(d, 'run')
    @patch.object(d, 'local_environment', return_value={'AGENT_HOST_PORT':'8000'})
    @patch.object(d, 'inspect_container', return_value=None)
    @patch.object(d, 'docker', return_value='linux')
    def test_preflight_failure_blocks_up(self, docker, inspect, env, run, compose, wait):
        compose.side_effect = [json.dumps(config()), None, d.DeploymentError('preflight failed')]
        with self.assertRaises(d.DeploymentError):
            d.start(360)
        self.assertEqual(compose.call_count, 3)
        wait.assert_not_called()

    @patch.object(d, 'docker', return_value='linux')
    @patch.object(d, 'inspect_container', return_value=item())
    @patch.object(d, 'local_environment')
    def test_running_start_is_safe(self, env, inspect, docker):
        with self.assertRaises(d.DeploymentError):
            d.start(360)
        env.assert_not_called()

    @patch.object(d, 'time')
    @patch.object(d, 'api')
    @patch.object(d, 'inspect_container')
    def test_wait_for_health(self, inspect, api, clock):
        clock.monotonic.side_effect = [0, 1, 3]
        inspect.side_effect = [item(health='starting'), item()]
        api.return_value = {'status':'ready', 'worker_alive':True, 'optimize_reads':False, 'recovery_failed':False}
        d.wait_ready(10)
        clock.sleep.assert_called_once_with(2)

    @patch.object(d, 'time')
    @patch.object(d, 'inspect_container', return_value=item(state='exited'))
    def test_exited_before_ready(self, inspect, clock):
        clock.monotonic.side_effect = [0, 1]
        with self.assertRaises(d.DeploymentError):
            d.wait_ready(10)

    @patch.object(d, 'docker')
    @patch.object(d, 'inspect_container', return_value=item())
    def test_stop_preserves_container_and_volume(self, inspect, docker):
        d.stop()
        docker.assert_called_once_with('stop', '--time', '30', d.CONTAINER)

    @patch.object(d, 'docker')
    @patch.object(d, 'inspect_container', return_value=None)
    def test_stopped_logs_use_read_only_existing_volume(self, inspect, docker):
        d.logs(20, False)
        self.assertEqual(docker.call_args_list[0], call('volume', 'inspect', d.VOLUME, capture=True))
        args = docker.call_args_list[1].args
        self.assertIn('--read-only', args)
        self.assertIn('none', args)
        self.assertIn('never', args)
        self.assertIn(f'type=volume,source={d.VOLUME},target=/var/log/ibm-agent,readonly', args)

    def test_live_port_validation(self):
        self.assertEqual(d.actual_port(item()), 8000)
        bad = item(); bad['NetworkSettings']['Ports']['8000/tcp'][0]['HostIp'] = '0.0.0.0'
        with self.assertRaises(d.DeploymentError):
            d.actual_port(bad)


if __name__ == '__main__':
    unittest.main()
