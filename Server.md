# TranSPARQL server

Build the WAR with `./gradlew war` and deploy `build/libs/TranSPARQL.war`
to a Jakarta Servlet 6.1 container such as Jetty 12 EE 11. With the
`/TranSPARQL` context path, the interactive query page is
`/TranSPARQL/query.html` and the API base path is
`/TranSPARQL/api/`. The page shows SPARQL bindings in a table and
groups prediction scores by variable. Expand **Raw JSON** to inspect the
original response.

## Submit a query

Send a SPARQL SELECT or TranSPARQL query as the request body.

```sh
curl -X POST 'http://localhost:8080/TranSPARQL/api/query' \
  -H 'Content-Type: application/sparql-query' \
  --data-binary @query.rq
```

Put predictors such as `??license(0.9)` in simple triples in the outer
`WHERE` group. Use one predictor and two constant terms per prediction triple.
The server reads the configured RDF graph, computes independent prediction
patterns in parallel, and executes the rewritten SPARQL against a read-only
union of the original graph and predicted triples. `FROM`, `FROM NAMED`, and
`SERVICE` are unavailable on the server endpoint.

The response separates the final query results from the prediction scores.
This example shows one result for `?license`.

```json
{
  "SPARQL": {
    "head": {
      "vars": ["license"]
    },
    "results": {
      "bindings": [
        {
          "license": {
            "type": "uri",
            "value": "http://creativecommons.org/licenses/GPL/2.0/"
          }
        }
      ]
    }
  },
  "Prediction": {
    "license": {
      "http://creativecommons.org/licenses/GPL/2.0/": 0.94
    }
  },
  "PredictionScoreMode": "confidence"
}
```

- `SPARQL.results.bindings` lists the final result rows. Each row gives the
  values bound to the selected variables. Here, `?license` is bound to one URI.
- `Prediction.license` lists the candidates and model scores for
  `??license(...)`. In this example the estimated confidence is 94%, so it
  passes a threshold of `0.9`. An empty candidate object means none passed.
- The final rows can include facts already in the RDF graph. They can also
  exclude predicted candidates when other query conditions fail.

[Confidence mode](README.md#prediction-confidence) is the default. Supply
model-specific calibration coefficients in `paramsFile` to run prediction
queries. The query page displays confidences as percentages. For older
queries with distance thresholds, set `predictionScoreMode=distance` in
`paramsFile`.

## Select prediction models

Configure `predictionModels` at server startup to make TransE, TransR, or
ComplEx available. The server trains each configured model on the same RDF
graph. It uses `defaultModel` for requests without model selection. For
single-model selection, add `?model=ComplEx` to a raw query request. Use a JSON
request to choose models for individual patterns by predicate IRI. A predictor
in the predicate position uses the request's `model` or the server default.

```json
{
  "query": "PREFIX ex: <http://ex.com/> SELECT ?x ?y WHERE { ex:a ex:r ??x(0.5) . ex:b ex:s ??y(0.5) . }",
  "model": "TransE",
  "modelsByPredicate": {"http://ex.com/s": "ComplEx"}
}
```

This JSON request uses the same `POST /query` endpoint with
`Content-Type: application/json`. `GET /query` lists the graph entities.
The older `POST /query0` endpoint accepts JSON triple rows and returns the
original `resultset` and `score` string fields.

## Configure the server

The bundled `server.properties` loads `sample.ttl` from the server working
directory and enables TransE. Supply an external properties file with the
Java system property `transparql.serverConfig` when deploying a different
graph or set of models.

```properties
rdfFile=graph.ttl
lang=TURTLE
predictionModels=TransE,TransR,ComplEx
defaultModel=TransE
searchParallelism=8
paramsFile=params.properties
```

Relative graph and parameter paths are resolved from the external server
configuration's directory. The `paramsFile` setting is optional and defaults
to the bundled embedding settings.
