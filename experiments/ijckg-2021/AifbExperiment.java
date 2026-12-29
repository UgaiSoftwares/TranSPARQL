import com.fujitsu.labs.transe.ComplEx;
import com.fujitsu.labs.transe.Embedding;
import com.fujitsu.labs.transe.TransE;
import com.fujitsu.labs.transe.TransR;
import kotlin.Triple;
import org.apache.jena.query.Query;
import org.apache.jena.query.QueryExecutionFactory;
import org.apache.jena.query.QueryFactory;
import org.apache.jena.rdf.model.Model;
import org.apache.jena.rdf.model.ModelFactory;
import org.apache.jena.rdf.model.RDFNode;
import org.apache.jena.riot.Lang;
import org.apache.jena.riot.RDFParser;
import org.apache.jena.riot.lang.LabelToNode;
import org.apache.jena.vocabulary.RDF;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.TreeMap;
import java.util.TreeSet;
import java.util.function.Supplier;

class AifbExperiment {
    private static final String SUBJECT = "http://www.aifb.uni-karlsruhe.de/Personen/viewPersonOWL/id1909instance";
    private static final float THRESHOLD = 0.5f;
    private static final int WARMUP = 20;
    private static final int REPETITIONS = 50;

    public static void main(String[] args) {
        if (args.length != 3) {
            throw new IllegalArgumentException("Usage: AifbExperiment AIFB.n3 params.properties TransE|TransR|ComplEx|Hybrid");
        }
        var modelName = args[2];
        var graph = ModelFactory.createDefaultModel();
        RDFParser.source(args[0]).lang(Lang.N3).labelToNode(LabelToNode.createIncremental()).parse(graph);
        if (!graph.contains(graph.createResource(SUBJECT), RDF.type)) {
            throw new IllegalArgumentException("Benchmark subject must have an observed rdf:type in AIFB");
        }
        var triples = new ArrayList<Triple<String, String, String>>();
        var entities = new TreeSet<String>();
        var predicates = new TreeSet<String>();
        var statements = graph.listStatements();
        try {
            statements.forEachRemaining(statement -> {
                String head = statement.getSubject().toString();
                String tail = statement.getObject().toString();
                String relation = statement.getPredicate().getURI();
                entities.add(head);
                entities.add(tail);
                predicates.add(relation);
                triples.add(new Triple<>(head, tail, relation));
            });
        } finally {
            statements.close();
        }
        var names = List.copyOf(entities);
        var relations = List.copyOf(predicates);
        var facts = triples.stream().sorted(Comparator
            .comparing(Triple<String, String, String>::getFirst)
            .thenComparing(Triple::getThird)
            .thenComparing(Triple::getSecond)).toList();
        System.out.printf("model=%s triples=%d entities=%d relations=%d%n", modelName, facts.size(), names.size(), relations.size());

        Embedding embedding = switch (modelName) {
            case "TransE", "Hybrid" -> new TransE(args[1]);
            case "TransR" -> new TransR(args[1]);
            case "ComplEx" -> new ComplEx(args[1]);
            default -> throw new IllegalArgumentException("Unknown model " + modelName);
        };
        long trainingStart = System.nanoTime();
        embedding.prepare(names, relations, facts).run();
        Supplier<Map<String, Float>> predictor = modelName.equals("Hybrid")
            ? classifier(graph, names, embedding.getEntityVec())
            : () -> embedding.predictTail0(SUBJECT, RDF.type.getURI());
        System.out.printf(Locale.ROOT, "preparation_and_training_ms=%.3f%n", elapsed(trainingStart));

        String sparql = "SELECT ?TYPE WHERE { <" + SUBJECT + "> a ?TYPE }";
        long coldStart = System.nanoTime();
        var cached = predictor.get();
        var predicted = execute(graph, QueryFactory.create(sparql), cached);
        double cold = elapsed(coldStart);
        var exact = execute(graph, QueryFactory.create(sparql), null);
        double warm = measure(() -> execute(graph, QueryFactory.create(sparql), cached), predicted);
        double baseline = measure(() -> execute(graph, QueryFactory.create(sparql), null), exact);
        long accepted = cached.values().stream().filter(score -> score < THRESHOLD).count();
        System.out.printf(Locale.ROOT,
            "first_ms=%.3f cached_median_ms=%.3f exact_median_ms=%.3f accepted=%d fuzzy_rows=%d exact_rows=%d min_score=%.6f%n",
            cold, warm, baseline, accepted, predicted.size(), exact.size(),
            cached.values().stream().mapToDouble(Float::doubleValue).min().orElse(Double.NaN));
        System.out.println("exact_types=" + exact);
        System.out.println("fuzzy_types=" + predicted);
        graph.close();
    }

    private static List<String> execute(Model source, Query query, Map<String, Float> scores) {
        Model graph = source;
        if (scores != null) {
            graph = ModelFactory.createDefaultModel().add(source);
            var subject = graph.createResource(SUBJECT);
            for (var candidate : scores.entrySet()) {
                if (candidate.getValue() < THRESHOLD) {
                    graph.add(subject, RDF.type, graph.createResource(candidate.getKey()));
                }
            }
        }
        try (var execution = QueryExecutionFactory.create(query, graph)) {
            var result = new ArrayList<String>();
            var rows = execution.execSelect();
            while (rows.hasNext()) result.add(rows.next().get("TYPE").toString());
            Collections.sort(result);
            return result;
        } finally {
            if (scores != null) graph.close();
        }
    }

    private static double measure(Supplier<List<String>> query, List<String> expected) {
        for (int i = 0; i < WARMUP; i++) query.get();
        var samples = new double[REPETITIONS];
        for (int i = 0; i < samples.length; i++) {
            long start = System.nanoTime();
            var actual = query.get();
            samples[i] = elapsed(start);
            if (!actual.equals(expected)) throw new AssertionError("Unstable query result");
        }
        Arrays.sort(samples);
        int middle = samples.length / 2;
        return (samples[middle - 1] + samples[middle]) / 2;
    }

    private static double elapsed(long start) {
        return (System.nanoTime() - start) / 1e6;
    }

    private static Supplier<Map<String, Float>> classifier(Model graph, List<String> names, float[][] vectors) {
        var nameIds = new HashMap<String, Integer>();
        for (int i = 0; i < names.size(); i++) nameIds.put(names.get(i), i);
        var labels = new TreeMap<String, TreeSet<String>>();
        var vocabulary = new TreeSet<String>();
        var statements = graph.listStatements(null, RDF.type, (RDFNode) null);
        try {
            statements.forEachRemaining(statement -> {
                if (!statement.getObject().isURIResource()) return;
                var name = statement.getSubject().toString();
                var label = statement.getResource().getURI();
                if (!name.equals(SUBJECT)) {
                    vocabulary.add(label);
                    labels.computeIfAbsent(name, ignored -> new TreeSet<>()).add(label);
                }
            });
        } finally {
            statements.close();
        }
        var types = List.copyOf(vocabulary);
        var features = new ArrayList<float[]>();
        var targets = new ArrayList<boolean[]>();
        for (var entry : labels.entrySet()) {
            features.add(vectors[nameIds.get(entry.getKey())]);
            var target = new boolean[types.size()];
            for (int i = 0; i < types.size(); i++) target[i] = entry.getValue().contains(types.get(i));
            targets.add(target);
        }
        var classifier = new TypeClassifier(vectors[0].length, types.size());
        classifier.train(features, targets);
        System.out.printf("hybrid_training_subjects=%d hybrid_types=%d%n", features.size(), types.size());
        var input = vectors[nameIds.get(SUBJECT)];
        return () -> {
            var logits = classifier.predict(input);
            var scores = new LinkedHashMap<String, Float>();
            for (int i = 0; i < types.size(); i++) {
                // Non-negative binary loss for a candidate positive type.
                double loss = Math.log1p(Math.exp(-Math.abs(logits[i]))) + Math.max(-logits[i], 0f);
                double sigmoidLoss = 1 / (1 + Math.exp(-loss));
                scores.put(types.get(i), (float) ((sigmoidLoss + 1) / 2));
            }
            return scores;
        };
    }

    private static class TypeClassifier {
        private static final int HIDDEN = 32;
        private static final int EPOCHS = 10;
        private static final float RATE = 0.01f;
        private final float[][] inputWeights;
        private final float[][] outputWeights;
        private final float[] hiddenBias = new float[HIDDEN];
        private final float[] outputBias;

        TypeClassifier(int inputSize, int types) {
            var random = new Random(42);
            inputWeights = weights(HIDDEN, inputSize, random);
            outputWeights = weights(types, HIDDEN, random);
            outputBias = new float[types];
        }

        private static float[][] weights(int rows, int columns, Random random) {
            var result = new float[rows][columns];
            float bound = 1f / (float) Math.sqrt(columns);
            for (var row : result) {
                for (int i = 0; i < columns; i++) row[i] = (2 * random.nextFloat() - 1) * bound;
            }
            return result;
        }

        private static void affine(float[][] weights, float[] bias, float[] from, float[] to) {
            for (int row = 0; row < weights.length; row++) {
                float score = bias[row];
                for (int i = 0; i < from.length; i++) score += weights[row][i] * from[i];
                to[row] = score;
            }
        }

        private void forward(float[] input, float[] hidden, float[] output) {
            affine(inputWeights, hiddenBias, input, hidden);
            for (int i = 0; i < hidden.length; i++) hidden[i] = Math.max(0f, hidden[i]);
            affine(outputWeights, outputBias, hidden, output);
        }

        float[] predict(float[] input) {
            var output = new float[outputBias.length];
            forward(input, new float[HIDDEN], output);
            return output;
        }

        void train(List<float[]> features, List<boolean[]> targets) {
            var hidden = new float[HIDDEN];
            var output = new float[outputBias.length];
            var delta = new float[HIDDEN];
            for (int epoch = 0; epoch < EPOCHS; epoch++) {
                for (int row = 0; row < features.size(); row++) {
                    var input = features.get(row);
                    forward(input, hidden, output);
                    Arrays.fill(delta, 0f);
                    for (int type = 0; type < output.length; type++) {
                        float probability = (float) (1 / (1 + Math.exp(-output[type])));
                        float gradient = probability - (targets.get(row)[type] ? 1f : 0f);
                        for (int i = 0; i < HIDDEN; i++) {
                            delta[i] += gradient * outputWeights[type][i];
                            outputWeights[type][i] -= RATE * gradient * hidden[i];
                        }
                        outputBias[type] -= RATE * gradient;
                    }
                    for (int i = 0; i < HIDDEN; i++) {
                        if (hidden[i] == 0f) continue;
                        for (int j = 0; j < input.length; j++) inputWeights[i][j] -= RATE * delta[i] * input[j];
                        hiddenBias[i] -= RATE * delta[i];
                    }
                }
            }
        }
    }
}
