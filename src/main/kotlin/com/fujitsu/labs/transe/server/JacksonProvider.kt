package com.fujitsu.labs.transe.server

import tools.jackson.jakarta.rs.json.JacksonJsonProvider
import jakarta.ws.rs.ext.Provider

@Provider
class JacksonProvider : JacksonJsonProvider()
