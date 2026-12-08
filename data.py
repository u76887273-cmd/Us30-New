import logging
import os
from pathlib import Path
from typing import Optional

from twisted.internet import reactor, defer
from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints

log = logging.getLogger(__name__)

class CTraderMarketFetcher:
    def __init__(self, client_id, client_secret, access_token, ...):
        self.client_id = client_id
        self.client_secret = client_secret
        self.access_token = access_token
        self.account_id: Optional[int] = None
        self.symbol_id: Optional[int] = None
        self.symbol_name: str = ""
        self.price_scale: float = 100.0
        self.m5_done = False
        self.quote_done = False
        self.shutting_down = False
        self.latest_m5_close: Optional[float] = None
        # ... deferreds / calls ...

    def run(self):
        # setup callbacks, start reactor
        ...

    @defer.inlineCallbacks
    def authenticate_and_fetch(self):
        # linear-looking async flow
        yield self.app_auth()
        yield self.discover_account()
        yield self.account_auth()
        yield self.discover_symbol()
        yield self.request_market_data()

    def on_spot_event(self, event):
        # use self.price_scale derived from symbol.digits
        ...
