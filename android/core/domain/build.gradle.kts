import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.serialization)
}

// Pure Kotlin/JVM: no Android dependency, so the whole domain is tested with fast JVM unit tests.
// Bytecode target 17 keeps it consumable by Android modules.
java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
        allWarningsAsErrors.set(true)
        freeCompilerArgs.add("-Xjsr305=strict")
    }
    explicitApi()
}

dependencies {
    implementation(libs.kotlinx.serialization.json)

    testImplementation(kotlin("test"))
    testImplementation(platform(libs.junit.bom))
    testImplementation(libs.junit.jupiter)
    testRuntimeOnly(libs.junit.platform.launcher)
}

val contractsDir = rootProject.layout.projectDirectory.dir("../contracts")

tasks.test {
    useJUnitPlatform()
    // Golden fixtures are produced by the Python reference implementation (research/).
    inputs.dir(contractsDir).withPropertyName("contracts").withPathSensitivity(PathSensitivity.RELATIVE)
    systemProperty("eyegaze.contracts", contractsDir.asFile.absolutePath)
    // The shipped communication boards are validated by the domain tests.
    val boardsDir = rootProject.layout.projectDirectory.dir("app/src/main/assets/boards")
    inputs.dir(boardsDir).withPropertyName("boards").withPathSensitivity(PathSensitivity.RELATIVE)
    systemProperty("eyegaze.boards", boardsDir.asFile.absolutePath)
    testLogging {
        events("failed")
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
