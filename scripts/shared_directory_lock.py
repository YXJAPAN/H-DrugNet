"""Shared-filesystem exclusion using atomic directory creation, not advisory flock."""
import json
import os
from pathlib import Path
import socket
import time
import uuid


class SharedDirectoryLock:
    def __init__(self,path):
        self.path=Path(path);self.token=uuid.uuid4().hex;self.closed=False
        self.path.parent.mkdir(parents=True,exist_ok=True)
        try:self.path.mkdir()
        except FileExistsError as exc:
            raise BlockingIOError(f'Shared lock already held: {self.path}. Do not delete it while a task is running.') from exc
        self.owner={'token':self.token,'hostname':socket.gethostname(),'pid':os.getpid(),'created_at':time.time()}
        (self.path/'owner.json').write_text(json.dumps(self.owner,indent=2))

    def close(self):
        if self.closed:return
        owner=self.path/'owner.json'
        if owner.exists() and json.loads(owner.read_text()).get('token')==self.token:
            owner.unlink();self.path.rmdir()
        self.closed=True

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
