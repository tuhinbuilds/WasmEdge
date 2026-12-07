// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The WasmEdge Authors

#include "vm/component_vm.h"

#include "common/errinfo.h"
#include "common/spdlog.h"
#include "plugin/plugin.h"
#ifdef WASMEDGE_USE_LLVM
#include "llvm/compiler.h"
#include "llvm/jit.h"
#endif

#include <algorithm>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

using namespace std::literals;

namespace WasmEdge {
namespace VM {

ComponentVM::ComponentVM(const Configure &Conf)
    : Conf(Conf), Stage(VMStage::Inited),
      LoaderEngine(Conf, &Executor::Executor::Intrinsics),
      ValidatorEngine(Conf), CoreExecutorEngine(Conf, &Stat),
      Store(std::make_unique<Runtime::Component::StoreManager>()),
      StoreRef(*Store), ExecutorEngine(CoreExecutorEngine) {
  unsafeInitVM();
}

ComponentVM::ComponentVM(const Configure &Conf,
                         Runtime::Component::StoreManager &S)
    : Conf(Conf), Stage(VMStage::Inited),
      LoaderEngine(Conf, &Executor::Executor::Intrinsics),
      ValidatorEngine(Conf), CoreExecutorEngine(Conf, &Stat), StoreRef(S),
      ExecutorEngine(CoreExecutorEngine) {
  unsafeInitVM();
}

ComponentVM::~ComponentVM() {
  // The importers go before the hosts they import from.
  if (auto *CompInst = ActiveCompInst.release()) {
    unregisterLazyInstances(*CompInst);
    CompInst->terminate();
  }
  for (const auto &Item : RegCompInsts) {
    if (Item) {
      unregisterLazyInstances(*Item);
    }
  }
  cleanupCompInstContainer(RegCompInsts);
  cleanupCompInstContainer(PlugInCompInsts);
#ifdef WASMEDGE_USE_LLVM
  if (LazyEngine) {
    LazyEngine->clear();
  }
#endif
}

void ComponentVM::unsafeInitVM() {
#ifdef WASMEDGE_USE_LLVM
  if (Conf.getRuntimeConfigure().getRunMode() == RunMode::LazyJIT) {
    spdlog::warn(
        "Lazy JIT is an alpha and experimental feature, which is not ready for production use."sv);
    LazyEngine = std::make_unique<LLVM::LazyJITEngine>(Conf);
    CoreExecutorEngine.registerLazyCompilationCallback(
        [this](const Runtime::Instance::FunctionInstance *FuncInst)
            -> Expect<void> { return LazyEngine->compileOnDemand(FuncInst); });
    ExecutorEngine.registerCoreModuleInstantiatedCallback(
        [this](const Runtime::Instance::ModuleInstance &ModInst,
               const AST::Module &Mod) {
          LazyEngine->registerInstance(ModInst, Mod);
        });
  }
#endif
  unsafeLoadPlugInHosts();
  unsafeRegisterPlugInHosts();
}

void ComponentVM::unsafeLoadPlugInHosts() {
  // Load the component instances of the plug-ins.
  cleanupCompInstContainer(PlugInCompInsts);
  for (const auto &Plugin : Plugin::Plugin::plugins()) {
    if (Conf.isForbiddenPlugins(Plugin.name())) {
      continue;
    }
    for (const auto &Component : Plugin.components()) {
      PlugInCompInsts.push_back(Component.create());
    }
  }
}

void ComponentVM::unsafeRegisterPlugInHosts() {
  for (auto &It : PlugInCompInsts) {
    ExecutorEngine.registerComponent(StoreRef, *It);
  }
}

Expect<void>
ComponentVM::unsafeRegisterComponent(std::string_view Name,
                                     const std::filesystem::path &Path) {
  EXPECTED_TRY(auto CompAST, LoaderEngine.parseComponent(Path));
  return unsafeRegisterComponent(
      Name, std::shared_ptr<AST::Component::Component>(std::move(CompAST)));
}

Expect<void> ComponentVM::unsafeRegisterComponent(std::string_view Name,
                                                  Span<const Byte> Code) {
  EXPECTED_TRY(auto CompAST, LoaderEngine.parseComponent(Code));
  return unsafeRegisterComponent(
      Name, std::shared_ptr<AST::Component::Component>(std::move(CompAST)));
}

Expect<void>
ComponentVM::unsafeRegisterComponent(std::string_view Name,
                                     const AST::Component::Component &CompAST) {
#ifdef WASMEDGE_USE_LLVM
  if (LazyEngine || Conf.getRuntimeConfigure().getRunMode() == RunMode::JIT) {
    auto Copy = std::make_shared<AST::Component::Component>();
    ExecutorEngine.copyComponent(CompAST, *Copy);
    return unsafeRegisterComponent(Name, Copy);
  }
#endif
  EXPECTED_TRY(ValidatorEngine.validate(CompAST));
  EXPECTED_TRY(auto CompInst,
               ExecutorEngine.registerComponent(StoreRef, CompAST, Name));
  RegCompInsts.push_back(std::move(CompInst));
  return {};
}

Expect<void> ComponentVM::unsafeRegisterComponent(
    std::string_view Name,
    const std::shared_ptr<AST::Component::Component> &CompAST) {
  if (!CompAST) {
    return Unexpect(ErrCode::Value::WrongVMWorkflow);
  }
  EXPECTED_TRY(ValidatorEngine.validate(*CompAST));
  EXPECTED_TRY(unsafeLoadJITExecutable(CompAST));
  EXPECTED_TRY(auto CompInst,
               ExecutorEngine.registerComponent(StoreRef, *CompAST, Name));
  RegCompInsts.push_back(std::move(CompInst));
  return {};
}

Expect<void> ComponentVM::unsafeRegisterComponent(
    const Runtime::Instance::ComponentInstance &CompInst) {
  return ExecutorEngine.registerComponent(StoreRef, CompInst);
}

Expect<void> ComponentVM::unsafeUnregisterComponent(std::string_view Name) {
  EXPECTED_TRY(StoreRef.unregisterInstance(Name));
  auto Iter = std::find_if(
      RegCompInsts.begin(), RegCompInsts.end(),
      [Name](const std::unique_ptr<Runtime::Instance::ComponentInstance>
                 &CompInst) {
        return CompInst && CompInst->getComponentName() == Name;
      });
  // An instance its user owns was only named in the store.
  if (Iter != RegCompInsts.end()) {
    auto *CompInst = Iter->release();
    RegCompInsts.erase(Iter);
    unregisterLazyInstances(*CompInst);
    CompInst->terminate();
  }
  return {};
}

Expect<void> ComponentVM::unsafeLoadWasm(const std::filesystem::path &Path) {
  EXPECTED_TRY(auto CompAST, LoaderEngine.parseComponent(Path));
  return unsafeLoadWasm(std::move(CompAST));
}

Expect<void> ComponentVM::unsafeLoadWasm(Span<const Byte> Code) {
  EXPECTED_TRY(auto CompAST, LoaderEngine.parseComponent(Code));
  return unsafeLoadWasm(std::move(CompAST));
}

Expect<void> ComponentVM::unsafeLoadWasm(
    std::unique_ptr<AST::Component::Component> CompAST) {
  Comp = std::move(CompAST);
  Stage = VMStage::Loaded;
  return {};
}

Expect<void> ComponentVM::unsafeValidate() {
  if (Stage < VMStage::Loaded || Comp == nullptr) {
    spdlog::error(ErrCode::Value::WrongVMWorkflow);
    return Unexpect(ErrCode::Value::WrongVMWorkflow);
  }
  EXPECTED_TRY(ValidatorEngine.validate(*Comp));
  Stage = VMStage::Validated;
  return {};
}

Expect<void> ComponentVM::unsafeLoadCoreJITExecutable(
    const std::shared_ptr<AST::Module> &Module) {
  if (!Module || Module->getSymbol()) {
    return {};
  }
#ifdef WASMEDGE_USE_LLVM
  if (LazyEngine) {
    EXPECTED_TRY(auto Exec, LazyEngine->prepare(Module));
    EXPECTED_TRY(LoaderEngine.loadExecutable(*Module, std::move(Exec)));
    return {};
  }
  LLVM::Compiler Compiler(Conf);
  Compiler.checkConfigure()
      .map_error([](uint32_t Err) {
        if (Err != ErrCode::Value::Success) {
          spdlog::error("Compiler Configure failed. Error code: {}, use "
                        "interpreter mode instead."sv,
                        Err);
        }
        return ErrCode::Value::Success;
      })
      .and_then([&]() { return Compiler.compile(*Module); })
      .map_error([](uint32_t Err) {
        if (Err != ErrCode::Value::Success) {
          spdlog::error("Compilation failed. Error code: {}, use "
                        "interpreter mode instead."sv,
                        Err);
        }
        return ErrCode::Value::Success;
      })
      .and_then([&](auto LLModule) {
        LLVM::JIT JIT(Conf);
        return JIT.load(std::move(LLModule));
      })
      .map_error([](uint32_t Err) {
        if (Err != ErrCode::Value::Success) {
          spdlog::warn(
              "JIT failed. Error code: {}, use interpreter mode instead."sv,
              Err);
        }
        return ErrCode::Value::Success;
      })
      .and_then([&](auto Exec) {
        return LoaderEngine.loadExecutable(*Module, std::move(Exec));
      })
      .map_error([](uint32_t Err) {
        if (Err != ErrCode::Value::Success) {
          spdlog::warn("Loader failed. Error code: {}, use interpreter "
                       "mode instead."sv,
                       Err);
        }
        return ErrCode::Value::Success;
      });
  return {};
#else
  return {};
#endif
}

Expect<void> ComponentVM::unsafeLoadComponentJITExecutable(
    AST::Component::Component &CompAST,
    const std::shared_ptr<AST::Component::Component> &Owner) {
  for (auto &Sec : CompAST.getSections()) {
    if (auto *CoreModSec =
            std::get_if<AST::Component::CoreModuleSection>(&Sec)) {
      auto ModPtr =
          std::shared_ptr<AST::Module>(Owner, &CoreModSec->getContent());
      EXPECTED_TRY(unsafeLoadCoreJITExecutable(ModPtr));
    } else if (auto *CompSec =
                   std::get_if<AST::Component::ComponentSection>(&Sec)) {
      if (CompSec->getContent()) {
        EXPECTED_TRY(
            unsafeLoadComponentJITExecutable(*CompSec->getContent(), Owner));
      }
    }
  }
  return {};
}

Expect<void> ComponentVM::unsafeLoadJITExecutable(
    const std::shared_ptr<AST::Component::Component> &CompAST) {
  if ((Conf.getRuntimeConfigure().getRunMode() != RunMode::JIT &&
       Conf.getRuntimeConfigure().getRunMode() != RunMode::LazyJIT) ||
      !CompAST) {
    return {};
  }
#ifdef WASMEDGE_USE_LLVM
  return unsafeLoadComponentJITExecutable(*CompAST, CompAST);
#else
  spdlog::warn("JIT was requested but WasmEdge was built without LLVM, "
               "falling back to interpreter."sv);
  return {};
#endif
}

void ComponentVM::unregisterLazyInstances(
    const Runtime::Instance::ComponentInstance &CompInst) noexcept {
#ifdef WASMEDGE_USE_LLVM
  if (!LazyEngine) {
    return;
  }
  for (const auto &CoreModInst : CompInst.getOwnedCoreModuleInstances()) {
    if (CoreModInst) {
      LazyEngine->unregisterInstance(*CoreModInst);
    }
  }
  for (const auto &NestedCompInst : CompInst.getOwnedComponentInstances()) {
    if (NestedCompInst) {
      unregisterLazyInstances(*NestedCompInst);
    }
  }
#else
  (void)CompInst;
#endif
}

Expect<void> ComponentVM::unsafeInstantiate() {
  if (Stage < VMStage::Validated || Comp == nullptr) {
    spdlog::error(ErrCode::Value::WrongVMWorkflow);
    return Unexpect(ErrCode::Value::WrongVMWorkflow);
  }
  EXPECTED_TRY(unsafeLoadJITExecutable(Comp));
  // Release the old instance only after the instantiation succeeds, so a
  // failed re-instantiation keeps it active.
  EXPECTED_TRY(auto NewCompInst,
               ExecutorEngine.instantiateComponent(StoreRef, *Comp));
  if (auto *CompInst = ActiveCompInst.release()) {
    unregisterLazyInstances(*CompInst);
    CompInst->terminate();
  }
  ActiveCompInst = std::move(NewCompInst);
  Stage = VMStage::Instantiated;
  return {};
}

Expect<std::vector<std::pair<ComponentValVariant, ComponentValType>>>
ComponentVM::unsafeExecute(std::string_view Func,
                           Span<const ComponentValVariant> Params,
                           Span<const ComponentValType> ParamTypes) {
  if (unlikely(!ActiveCompInst)) {
    spdlog::error(ErrCode::Value::WrongInstanceAddress);
    spdlog::error(ErrInfo::InfoExecuting("When invoking"sv, Func));
    return Unexpect(ErrCode::Value::WrongInstanceAddress);
  }
  return unsafeExecute(ActiveCompInst.get(), Func, Params, ParamTypes);
}

Expect<std::vector<std::pair<ComponentValVariant, ComponentValType>>>
ComponentVM::unsafeExecute(std::string_view CompName, std::string_view Func,
                           Span<const ComponentValVariant> Params,
                           Span<const ComponentValType> ParamTypes) {
  const auto *CompInst = StoreRef.findInstance(CompName);
  if (unlikely(CompInst == nullptr)) {
    spdlog::error(ErrCode::Value::WrongInstanceAddress);
    spdlog::error(ErrInfo::InfoExecuting(CompName, Func));
    return Unexpect(ErrCode::Value::WrongInstanceAddress);
  }
  return unsafeExecute(CompInst, Func, Params, ParamTypes);
}

Expect<std::vector<std::pair<ComponentValVariant, ComponentValType>>>
ComponentVM::unsafeExecute(const Runtime::Instance::ComponentInstance *CompInst,
                           std::string_view Func,
                           Span<const ComponentValVariant> Params,
                           Span<const ComponentValType> ParamTypes) {
  const auto *FuncInst = CompInst->findExportedFunction(Func);
  if (unlikely(FuncInst == nullptr)) {
    spdlog::error(ErrCode::Value::FuncNotFound);
    spdlog::error(ErrInfo::InfoExecuting(CompInst->getComponentName(), Func));
    return Unexpect(ErrCode::Value::FuncNotFound);
  }
  return ExecutorEngine.invoke(FuncInst, Params, ParamTypes)
      .map_error([CompInst, Func](auto E) {
        if (E != ErrCode::Value::Terminated) {
          spdlog::error(
              ErrInfo::InfoExecuting(CompInst->getComponentName(), Func));
        }
        return E;
      });
}

Async<Expect<std::vector<std::pair<ComponentValVariant, ComponentValType>>>>
ComponentVM::asyncExecute(std::string_view Func,
                          Span<const ComponentValVariant> Params,
                          Span<const ComponentValType> ParamTypes) {
  Expect<std::vector<std::pair<ComponentValVariant, ComponentValType>>> (
      ComponentVM::*FPtr)(std::string_view, Span<const ComponentValVariant>,
                          Span<const ComponentValType>) = &ComponentVM::execute;
  return {FPtr, *this, std::string(Func),
          std::vector(Params.begin(), Params.end()),
          std::vector(ParamTypes.begin(), ParamTypes.end())};
}

Async<Expect<std::vector<std::pair<ComponentValVariant, ComponentValType>>>>
ComponentVM::asyncExecute(std::string_view CompName, std::string_view Func,
                          Span<const ComponentValVariant> Params,
                          Span<const ComponentValType> ParamTypes) {
  Expect<std::vector<std::pair<ComponentValVariant, ComponentValType>>> (
      ComponentVM::*FPtr)(std::string_view, std::string_view,
                          Span<const ComponentValVariant>,
                          Span<const ComponentValType>) = &ComponentVM::execute;
  return {FPtr,
          *this,
          std::string(CompName),
          std::string(Func),
          std::vector(Params.begin(), Params.end()),
          std::vector(ParamTypes.begin(), ParamTypes.end())};
}

void ComponentVM::unsafeCleanup() {
  // The store entries naming the instances go first, then the importers.
  StoreRef.reset();
  if (auto *CompInst = ActiveCompInst.release()) {
    unregisterLazyInstances(*CompInst);
    CompInst->terminate();
  }
  for (const auto &Item : RegCompInsts) {
    if (Item) {
      unregisterLazyInstances(*Item);
    }
  }
  cleanupCompInstContainer(RegCompInsts);
  Comp.reset();
  Stat.clear();
  unsafeLoadPlugInHosts();
  unsafeRegisterPlugInHosts();
  LoaderEngine.reset();
  Stage = VMStage::Inited;
#ifdef WASMEDGE_USE_LLVM
  if (LazyEngine) {
    LazyEngine->clear();
  }
#endif
}

std::vector<std::pair<std::string, const AST::Component::FuncType &>>
ComponentVM::unsafeGetFunctionList() const {
  std::vector<std::pair<std::string, const AST::Component::FuncType &>> Map;
  if (ActiveCompInst) {
    ActiveCompInst->getFuncExports([&](const auto &FuncExports) {
      Map.reserve(FuncExports.size());
      for (const auto &[Name, Func] : FuncExports) {
        Map.emplace_back(Name, Func->getFuncType());
      }
    });
    // The functions of an exported instance list under `instance#func`.
    ActiveCompInst->getComponentInstanceExports([&](const auto &InstExports) {
      for (const auto &[InstName, Inst] : InstExports) {
        const std::string Prefix = InstName + "#";
        Inst->getFuncExports([&Map, &Prefix](const auto &FuncExports) {
          for (const auto &[Name, Func] : FuncExports) {
            Map.emplace_back(Prefix + Name, Func->getFuncType());
          }
        });
      }
    });
  }
  return Map;
}

const Runtime::Instance::ComponentInstance *
ComponentVM::unsafeGetActiveComponent() const {
  return ActiveCompInst.get();
}

} // namespace VM
} // namespace WasmEdge
