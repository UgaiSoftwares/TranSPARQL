import io.gitlab.arturbosch.detekt.Detekt
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jlleitschuh.gradle.ktlint.reporter.ReporterType

repositories {
    mavenCentral()
}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
    implementation("org.nd4j:nd4j-native-platform:0.9.1")
    implementation("com.opencsv:opencsv:5.12.0")
    implementation("commons-cli:commons-cli:1.11.0")
    implementation("org.apache.jena:jena-core:6.2.0")
    implementation("org.apache.jena:jena-arq:6.2.0")
    implementation("io.github.oshai:kotlin-logging-jvm:8.0.4")
    implementation("ch.qos.logback:logback-classic:1.6.6")
//    implementation("ch.qos.logback:logback-access:1.4.14")
    implementation("org.glassfish.jersey.containers:jersey-container-servlet:4.0.3")
    implementation("org.glassfish.jersey.inject:jersey-hk2:4.0.3")
    implementation("org.glassfish.jersey.media:jersey-media-multipart:4.0.3")
    implementation("tools.jackson.core:jackson-databind:3.2.4")
    implementation("tools.jackson.jakarta.rs:jackson-jakarta-rs-json-provider:3.2.4")
    val swaggerVersion = "3.0.0"
    implementation("io.swagger.core.v3:swagger-rest:$swaggerVersion")
    implementation("io.swagger.core.v3:swagger-rest-servlet-initializer:$swaggerVersion")
    implementation("io.swagger.core.v3:swagger-annotations:$swaggerVersion")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.assertj:assertj-core:3.27.7")
    testImplementation("com.nhaarman.mockitokotlin2:mockito-kotlin:2.2.0")
    providedCompile("jakarta.platform:jakarta.jakartaee-api:11.0.0")
//  detektPlugins("io.gitlab.arturbosch.detekt:detekt-formatting:1.0.0-RC13")
}

plugins {
    kotlin("jvm") version "2.4.21"
    application
    java
    id("org.jetbrains.dokka") version "2.2.0"
    id("io.gitlab.arturbosch.detekt") version "1.23.8"
    id("com.gradleup.shadow") version "9.6.1"
    id("com.github.jk1.dependency-license-report") version "3.1.5"
    id("com.github.spotbugs") version "6.5.13"
    id("com.diffplug.spotless") version "8.12.0"
    id("org.jlleitschuh.gradle.ktlint") version "15.0.0"
    id("org.gretty") version "5.1.0"
//  checkstyle
    war
    jacoco
}

application {
    mainClass.set("com.fujitsu.labs.transe.example.Example1Kt")
}

tasks {
    "wrapper"(Wrapper::class) {
        distributionType = Wrapper.DistributionType.ALL
    }

    jar {
        manifest {
            attributes(mapOf("Main-Class" to application.mainClass))
        }
    }

    compileKotlin {
        compilerOptions.jvmTarget.set(JvmTarget.JVM_11)
        doLast { println("Finished compiling Kotlin source code") }
    }

    compileTestKotlin {
        compilerOptions.jvmTarget.set(JvmTarget.JVM_11)
        doLast { println("Finished compiling Kotlin Test source code") }
    }

    compileJava {
        options.encoding = "UTF-8"
        options.compilerArgs.addAll(listOf("-Xlint:deprecation"))
        sourceCompatibility = "11"
        targetCompatibility = "11"
    }

    compileTestJava {
        options.encoding = "UTF-8"
        options.compilerArgs.addAll(listOf("-Xlint:deprecation"))
        sourceCompatibility = "11"
        targetCompatibility = "11"
    }

    jacocoTestReport {
        reports {
            xml.required.set(false)
            csv.required.set(false)
//            html.outputLocation.set(layout.buildDirectory.dir("jacocoHtml"))
        }
    }

    withType<JacocoReport> {
        dependsOn("test")
        executionData(withType<Test>())
        classDirectories.setFrom(files(listOf("build/classes/kotlin/main")))
        //  sourceDirectories = files(listOf("src/main/java", "src/main/kotlin"))
        sourceDirectories.setFrom(files(listOf("src/main/java", "src/main/kotlin")))
    }

    test {
        testLogging {
//            exceptionFormat = TestExceptionFormat.FULL
            showStandardStreams = true
        }
    }

    withType<Detekt>().configureEach {
        // Target version of the generated JVM bytecode. It is used for type resolution.
        jvmTarget = "11"
        reports {
            // observe findings in your browser with structure and code snippets
            html.required.set(true)
            // checkstyle like format mainly for integrations like Jenkins
            xml.required.set(true)
            // similar to the console output, contains issue signature to manually edit baseline files
            txt.required.set(true)
            // standardized SARIF format (https://sarifweb.azurewebsites.net/) to support integrations
            // with Github Code Scanning
            sarif.required.set(true)
        }
    }

    shadowJar {
        manifest {
            attributes["Main-Class"] = application.mainClass
        }
        // Some runtime classes are discovered through Java services and reflection.
        mergeServiceFiles()
        filesMatching("META-INF/services/**") {
            duplicatesStrategy = DuplicatesStrategy.INCLUDE
        }
    }
}

ktlint {
    verbose.set(true)
    version.set("2.0.0")
    outputToConsole.set(true)
    coloredOutput.set(true)
    reporters {
        reporter(ReporterType.CHECKSTYLE)
        reporter(ReporterType.JSON)
        reporter(ReporterType.HTML)
    }
    filter {
        exclude("**/style-violations.kt")
    }
}

detekt {
    source.from(files("src/main/kotlin"))
    buildUponDefaultConfig = true // preconfigure defaults
    allRules = false // activate all available (even unstable) rules.
    // point to your custom config defining rules to run, overwriting default behavior
    config.from(files("$projectDir/config/detekt/detekt.yml"))
//    baseline = file("$projectDir/config/baseline.xml") // a way of suppressing issues before introducing detekt
}

gretty {
    servletContainer = "jetty12ee11"
}

jacoco {
    toolVersion = "0.8.16"
}

spotbugs {
    ignoreFailures.set(true)
}

spotless {
    java {
        target("src/*/java/**/*.java")
        targetExclude("src/jte-classes/**/*.java", "jte-classes/**/*.java")
        // Use the default importOrder configuration
        importOrder()
        removeUnusedImports()

        // Choose one of these formatters.
        googleJavaFormat("1.28.0") // has its own section below
        formatAnnotations() // fixes formatting of type annotations, see below
    }
}
