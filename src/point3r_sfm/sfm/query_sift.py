"""CPU SIFT extraction in isolated per-query databases."""
import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
import subprocess
import sys


def extract(directory, camera_params):
    import pycolmap

    directory = Path(directory)
    options = pycolmap.SiftExtractionOptions()
    options.num_threads = 8
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = 'PINHOLE'
    reader.camera_params = camera_params
    pycolmap.extract_features(
        str(directory / 'query.db'), str(directory), image_list=['frame.png'],
        camera_mode=pycolmap.CameraMode.SINGLE, camera_model='PINHOLE',
        reader_options=reader, sift_options=options, device=pycolmap.Device.cpu,
    )


def serve():
    # Keep native library output out of the response pipe.
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1) as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        for line in sys.stdin:
            directory, camera_params = json.loads(line)
            extract(directory, camera_params)
            print('ok', file=reply)


class QuerySiftWorker:
    def __init__(self):
        self.process = None

    def extract(self, directory, camera_params, log, timeout=30):
        if self.process is None:
            self.process = subprocess.Popen(
                [sys.executable, '-B', str(Path(__file__).resolve()), '--resident'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, bufsize=1,
            )
        process = self.process
        try:
            process.stdin.write(json.dumps([str(directory), camera_params]) + '\n')
            process.stdin.flush()
            with DefaultSelector() as selector:
                selector.register(process.stdout, EVENT_READ)
                if not selector.select(timeout):
                    raise subprocess.TimeoutExpired(process.args, timeout)
            if process.stdout.readline().strip() != 'ok':
                raise RuntimeError('resident SIFT worker exited before acknowledging extraction')
        except (OSError, RuntimeError, subprocess.TimeoutExpired):
            self.close()
            raise

    def close(self):
        if self.process is None:
            return
        process, self.process = self.process, None
        try:
            try:
                process.stdin.close()
            except OSError:
                pass  # The worker may already have exited.
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        finally:
            process.stdout.close()


if __name__ == '__main__':
    if sys.argv[1:] == ['--resident']:
        serve()
    else:
        extract(*sys.argv[1:])
