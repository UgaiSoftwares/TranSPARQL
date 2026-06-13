package com.fujitsu.labs.transe.server

import jakarta.ws.rs.ext.Provider
import tools.jackson.jakarta.rs.json.JacksonJsonProvider

@Provider
class JacksonProvider : JacksonJsonProvider()
